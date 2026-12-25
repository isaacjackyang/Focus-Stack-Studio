use super::*;

fn read(data: &[u8]) -> Result<Picture, Refusal> {
    super::read(data, Space::Srgb)
}

/// Writes the parts of a DNG file that the tests need.
pub struct File {
    big: bool,
    pub tags: Vec<(u16, u16, Vec<u8>)>,
    data: Vec<u8>,
}

impl File {
    /// `data` is one strip, `kind` 32803 for a mosaic and 34892 for three colours.
    pub fn new(big: bool, w: u32, h: u32, kind: u16, bits: u16, compression: u16, data: Vec<u8>) -> Self {
        let mut file = File { big, tags: vec![], data };
        file.bytes(50706, &[1, 4, 0, 0]);
        file.long(256, &[w]);
        file.long(257, &[h]);
        let c: u16 = if kind == 32803 { 1 } else { 3 };
        for (tag, v) in [(258, bits), (259, compression), (262, kind), (277, c), (284, 1)] {
            file.short(tag, &[v]);
        }
        file.long(278, &[h]);
        file.long(279, &[file.data.len() as u32]);
        if kind == 32803 {
            file.short(33421, &[2, 2]);
            file.bytes(33422, &[0, 1, 1, 2]);
        }
        file
    }
    pub fn put(&mut self, tag: u16, kind: u16, bytes: Vec<u8>) {
        self.tags.retain(|t| t.0 != tag);
        self.tags.push((tag, kind, bytes));
    }
    pub fn bytes(&mut self, tag: u16, v: &[u8]) {
        self.put(tag, 1, v.to_vec());
    }
    pub fn short(&mut self, tag: u16, v: &[u16]) {
        let big = self.big;
        self.put(tag, 3, v.iter().flat_map(|v| if big { v.to_be_bytes() } else { v.to_le_bytes() }).collect());
    }
    pub fn long(&mut self, tag: u16, v: &[u32]) {
        let big = self.big;
        self.put(tag, 4, v.iter().flat_map(|v| if big { v.to_be_bytes() } else { v.to_le_bytes() }).collect());
    }
    pub fn fraction(&mut self, tag: u16, v: &[f64]) {
        let all: Vec<u32> = v.iter().flat_map(|v| [(v * 1e4).round() as i32 as u32, 10000]).collect();
        self.long(tag, &all);
        self.tags.last_mut().unwrap().1 = 10;
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.long(273, &[8]);
        self.tags.sort_by_key(|t| t.0);
        let big = self.big;
        let two = |v: usize| if big { (v as u16).to_be_bytes() } else { (v as u16).to_le_bytes() };
        let four = |v: usize| if big { (v as u32).to_be_bytes() } else { (v as u32).to_le_bytes() };
        let mut out = if big { b"MM\0\x2a".to_vec() } else { b"II\x2a\0".to_vec() };
        out.extend(four(8 + self.data.len()));
        out.extend(&self.data);
        let mut beyond = out.len() + 2 + 12 * self.tags.len() + 4;
        let mut rest: Vec<u8> = vec![];
        out.extend(two(self.tags.len()));
        for (tag, kind, bytes) in &self.tags {
            out.extend(two(*tag as usize));
            out.extend(two(*kind as usize));
            out.extend(four(bytes.len() / [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8][*kind as usize]));
            if bytes.len() <= 4 {
                out.extend(bytes.iter().chain(&[0; 4]).take(4));
            } else {
                out.extend(four(beyond));
                rest.extend(bytes);
                beyond += bytes.len();
            }
        }
        out.extend([0; 4]);
        out.extend(rest);
        out
    }
}

/// Undoes the curve of sRGB.
fn linear(v: u16) -> f32 {
    let v = f32::from(v) / 65535.0;
    if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

/// A soft scene with a line, in the numbers of the sensor.
fn scene(x: usize, y: usize) -> [f32; 3] {
    let wave = |a: f32, b: f32| 0.5 + 0.4 * (x as f32 * a + y as f32 * b).sin();
    let line = if x + y == 90 { 0.4 } else { 1.0 };
    [wave(0.05, 0.02) * line, wave(0.04, 0.03) * line, wave(0.03, 0.05) * line]
}

const W: usize = 96;
const H: usize = 80;

fn mosaic(colours: [usize; 4], value: impl Fn(f32, usize, usize) -> u16) -> Vec<u16> {
    (0..W * H)
        .map(|i| (i % W, i / W))
        .map(|(x, y)| value(scene(x, y)[colours[(y & 1) * 2 + (x & 1)]], x, y))
        .collect()
}

fn little(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The mean difference from the scene, without the outermost pixels.
fn error(picture: &Picture) -> f32 {
    let mut sum = 0.0;
    for y in 4..H - 4 {
        for x in 4..W - 4 {
            let p = &picture.pixels.row(y)[3 * x..][..3];
            sum += (0..3).map(|k| (linear(p[k]) - scene(x, y)[k]).abs()).sum::<f32>();
        }
    }
    sum / ((W - 8) * (H - 8) * 3) as f32
}

#[test]
fn every_way_to_store_a_mosaic_gives_the_same_picture() {
    let value = |v: f32, _: usize, _: usize| (v * (4095.0 - 64.0) + 64.0).round() as u16;
    let numbers = mosaic([0, 1, 1, 2], value);
    let make = |big: bool, bits: u16, compression: u16, data: Vec<u8>| {
        let mut file = File::new(big, W as u32, H as u32, 32803, bits, compression, data);
        file.short(50714, &[64]);
        file.short(50717, &[4095]);
        read(&file.finish()).unwrap()
    };
    let plain = make(false, 16, 1, little(&numbers));
    assert_eq!((plain.size(), plain.bits), ((W, H), 16));
    assert!(error(&plain) < 0.004, "{}", error(&plain));

    assert_eq!(make(true, 16, 1, numbers.iter().flat_map(|v| v.to_be_bytes()).collect()), plain);
    let packed = numbers.chunks_exact(2).flat_map(|p| [(p[0] >> 4) as u8, (p[0] << 4 | p[1] >> 8) as u8, p[1] as u8]);
    assert_eq!(make(false, 12, 1, packed.collect()), plain);
    let mut zip = flate2::write::ZlibEncoder::new(vec![], flate2::Compression::fast());
    std::io::Write::write_all(&mut zip, &little(&numbers)).unwrap();
    assert_eq!(make(false, 16, 8, zip.finish().unwrap()), plain);

    // other sensors begin with another colour
    for colours in [[1, 0, 2, 1], [1, 2, 0, 1], [2, 1, 1, 0]] {
        let mut file = File::new(false, W as u32, H as u32, 32803, 16, 1, little(&mosaic(colours, value)));
        file.bytes(33422, &colours.map(|c| c as u8));
        file.short(50714, &[64]);
        file.short(50717, &[4095]);
        assert!(error(&read(&file.finish()).unwrap()) < 0.004, "{colours:?}");
    }
}

/// Sensors of new phones have four neighbours with the same colour, others have patterns of 6 × 6.
#[test]
fn larger_patterns_of_colours_are_known() {
    let quad: Vec<usize> = (0..16).map(|i| i % 4 / 2 + i / 8).collect();
    let six = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";
    let six: Vec<usize> = six.bytes().map(|c| "RGB".bytes().position(|k| k == c).unwrap()).collect();
    for (n, colours, most) in [(4, quad, 0.006), (6, six, 0.007)] {
        let numbers = (0..W * H).map(|i| {
            let (x, y) = (i % W, i / W);
            (scene(x, y)[colours[y % n * n + x % n]] * 65535.0) as u16
        });
        let mut file = File::new(false, W as u32, H as u32, 32803, 16, 1, little(&numbers.collect::<Vec<_>>()));
        file.short(33421, &[n as u16; 2]);
        file.bytes(33422, &colours.iter().map(|c| *c as u8).collect::<Vec<_>>());
        let picture = read(&file.finish()).unwrap();
        assert!(picture.size() == (W, H) && error(&picture) < most, "{n}: {}", error(&picture));
    }
}

#[test]
fn compressed_parts_are_exact() {
    // written by libjpeg-turbo and libjxl from (x * 37 + y * 91 + x * y * k) % 4096
    let expected = |c: usize| -> Vec<u16> {
        (0..16 * 16 * c).map(|i| (i / c % 16, i / c / 16, i % c)).map(|(x, y, k)| ((x * 37 + y * 91 + x * y * (k + 1)) % 4096) as u16).collect()
    };
    let one = [
        include_bytes!("samples/one_1.jpg").as_slice(),
        include_bytes!("samples/one_4.jpg"),
        include_bytes!("samples/one_5.jpg"),
        include_bytes!("samples/one_6.jpg"),
        include_bytes!("samples/one_7.jpg"),
    ];
    for (i, data) in one.iter().enumerate() {
        assert_eq!(ljpeg::decode(data).unwrap(), expected(1), "{i}");
        // a broken file must not stop the program
        (0..data.len()).for_each(|n| drop(ljpeg::decode(&data[..n])));
    }
    assert_eq!(ljpeg::decode(include_bytes!("samples/three.jpg")).unwrap(), expected(3));
    assert_eq!(jpeg_xl(include_bytes!("samples/three.jxl"), 16, 3).unwrap(), expected(3));
    assert_eq!(ljpeg::decode(b"\xff\xd8\xff\xc0\0\x02"), None);
}

fn opcodes(all: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut out = (all.len() as u32).to_be_bytes().to_vec();
    for (id, body) in all {
        for v in [*id, 0x0103_0000, 1, body.len() as u32] {
            out.extend(v.to_be_bytes());
        }
        out.extend(body);
    }
    out
}

#[test]
fn the_shade_of_the_lens_and_broken_pixels_are_repaired() {
    // the net has 3 × 3 points and is highest in the corners
    let gain = |x: f32, y: f32| 1.0 + (x - 0.5).abs() + (y - 0.5).abs();
    let map = |k: u32| {
        let mut body = vec![];
        for v in [k / 2, k % 2, H as u32, W as u32, 0, 1, 2, 2, 3, 3] {
            body.extend(v.to_be_bytes());
        }
        for v in [0.5f64, 0.5, 0.0, 0.0] {
            body.extend(v.to_be_bytes());
        }
        body.extend(1u32.to_be_bytes());
        for i in 0..9 {
            body.extend(gain((i % 3) as f32 / 2.0, (i / 3) as f32 / 2.0).to_be_bytes());
        }
        (9, body)
    };
    let shade = |x: usize, y: usize| gain((x as f32 + 0.5) / W as f32, (y as f32 + 0.5) / H as f32);
    let mut numbers = mosaic([0, 1, 1, 2], |v, x, y| (v / shade(x, y) * 65535.0).round() as u16);
    numbers[30 * W + 40] = 65535;
    numbers[51 * W + 21] = 0;
    let mut file = File::new(false, W as u32, H as u32, 32803, 16, 1, little(&numbers));
    let shaded = read(&file_copy(&file)).unwrap();
    file.bytes(51009, &opcodes(&(0..4).map(map).collect::<Vec<_>>()));
    let list = [0u32, 1, 1, 30, 40, 51, 21, 52, 22];
    file.bytes(51008, &opcodes(&[(5, list.iter().flat_map(|v| v.to_be_bytes()).collect())]));
    let good = read(&file.finish()).unwrap();
    assert!(error(&shaded) > 0.1 && error(&good) < 0.004, "{} {}", error(&shaded), error(&good));
    let at = |p: &Picture, x: usize, y: usize| linear(p.pixels.row(y)[3 * x + 1]);
    assert!((at(&good, 40, 30) - scene(40, 30)[1]).abs() < 0.03, "{}", at(&good, 40, 30));
    assert!((at(&good, 21, 51) - scene(21, 51)[1]).abs() < 0.03, "{}", at(&good, 21, 51));
}

fn file_copy(file: &File) -> Vec<u8> {
    File { big: file.big, tags: file.tags.clone(), data: file.data.clone() }.finish()
}

#[test]
fn bent_lines_are_straightened() {
    // the lens draws everything 5 % too far out at the corner
    let body = [1.0f64, 0.05, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5];
    let mut bytes = 1u32.to_be_bytes().to_vec();
    body.iter().for_each(|v| bytes.extend(v.to_be_bytes()));
    let (cx, cy) = (47.5f64, 39.5f64);
    let m = cx.hypot(cy);
    // a soft ring around the centre: its place in the file and in the result
    let ring = |r: f64| (-(r - 30.0).powi(2) / 18.0).exp();
    let numbers: Vec<u16> = (0..W * H * 3)
        .map(|i| ((i / 3 % W) as f64 - cx, (i / 3 / W) as f64 - cy))
        .map(|(x, y)| x.hypot(y))
        .map(|r| {
            // the place in the result that is read from here
            let mut from = r;
            for _ in 0..20 {
                from = r / (1.0 + 0.05 * (from / m).powi(2));
            }
            (ring(from) * 60000.0) as u16
        })
        .collect();
    let mut file = File::new(false, W as u32, H as u32, 34892, 16, 1, little(&numbers));
    file.bytes(51022, &opcodes(&[(1, bytes)]));
    let picture = read(&file.finish()).unwrap();
    for (x, y) in [(20, 30), (47, 10), (70, 60), (76, 40)] {
        let wanted = ring((x as f64 - cx).hypot(y as f64 - cy)) as f32 * 60000.0 / 65535.0;
        let got = linear(picture.pixels.row(y)[3 * x]);
        assert!((got - wanted).abs() < 0.01, "{x} {y}: {got} {wanted}");
    }
}

#[test]
fn colours_exposure_and_direction_follow_the_file() {
    // gray and orange as a sensor with this matrix sees them in daylight
    let to_sensor = [[1.048, -0.371, -0.119], [-0.432, 1.259, 0.194], [-0.061, 0.178, 0.541]];
    let to_xyz = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]];
    let apply = |m: &[[f64; 3]; 3], v: [f64; 3]| m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
    let sees = |rgb: [f64; 3]| apply(&to_sensor, apply(&to_xyz, rgb));
    let white = sees([1.0; 3]);
    let most = white.iter().copied().fold(0.0, f64::max);
    let colours = [[0.18, 0.18, 0.18], [0.5, 0.2, 0.05]];
    // the left half is gray
    let numbers: Vec<u16> = (0..40 * 20)
        .flat_map(|i| sees(colours[usize::from(i % 40 >= 20)]).map(|v| (v / most * 65535.0).round() as u16))
        .collect();
    let make = |exposure: f64, orientation: u16| {
        let mut file = File::new(false, 40, 20, 34892, 16, 1, little(&numbers));
        file.fraction(50721, &to_sensor.concat());
        file.short(50778, &[21]);
        file.fraction(50728, &white.map(|v| v / most));
        file.fraction(50730, &[exposure]);
        file.short(274, &[orientation]);
        read(&file.finish()).unwrap()
    };
    let at = |p: &Picture, x: usize, y: usize| [0, 1, 2].map(|k| f64::from(linear(p.pixels.row(y)[3 * x + k])));
    let near = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.003);
    let plain = make(0.0, 1);
    assert!(near(at(&plain, 5, 10), colours[0]), "{:?}", at(&plain, 5, 10));
    assert!(near(at(&plain, 35, 10), colours[1]), "{:?}", at(&plain, 35, 10));
    assert!(near(at(&make(-1.0, 1), 5, 10), [0.09; 3]));
    // brighter, but not cut off
    let bright = at(&make(2.0, 1), 5, 10);
    assert!(bright[0] > 0.4 && bright[0] < 0.6 && (bright[0] - bright[2]).abs() < 0.003, "{bright:?}");
    let turned = make(0.0, 6);
    assert_eq!(turned.size(), (20, 40));
    assert_eq!((at(&turned, 10, 5), at(&turned, 10, 35)), (at(&plain, 5, 10), at(&plain, 35, 10)));
}

#[test]
fn unknown_and_broken_files_are_refused() {
    let numbers = little(&mosaic([0, 1, 1, 2], |v, _, _| (v * 65535.0) as u16));
    let make = || File::new(false, W as u32, H as u32, 32803, 16, 1, numbers.clone());
    let good = make().finish();
    assert!(is_dng(&good) && read(&good).is_ok());
    let mut other = make();
    other.short(33421, &[6, 6]);
    assert!(matches!(read(&other.finish()), Err(Unknown(_))));
    let mut other = make();
    other.short(33421, &[2, 14]);
    assert!(matches!(read(&other.finish()), Err(Unknown(kind)) if kind.contains("2 × 14")));
    let mut other = make();
    other.short(259, &[34713]);
    assert!(matches!(read(&other.finish()), Err(Unknown(_))));
    // whatever is cut off or changed, the program goes on
    for n in (0..good.len()).step_by(97).chain(good.len() - 400..good.len()) {
        let _ = read(&good[..n]);
    }
    for i in (0..8).chain(8 + W * H * 2..good.len()) {
        for v in [0, 1, 255] {
            let mut bad = good.clone();
            bad[i] = v;
            let _ = read(&bad);
        }
    }
}
