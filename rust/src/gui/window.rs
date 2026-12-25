//! The window: on which graphics card it is drawn, and what happens when that card stops working.

use super::{App, Options, look};
use eframe::egui::{self, Vec2, vec2};
use eframe::egui_wgpu::WgpuSetup;
use eframe::wgpu::{Adapter, AdapterInfo, Backend, Backends, DeviceType, Surface};
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Interfaces to the graphics cards in the order to try them, and whether the processor may draw
/// instead of a card. The interface of the operating system comes first: the others depend on what
/// the maker of the card and other programs have installed.
const INTERFACES: [(Backends, bool); 4] = [
    (Backends::DX12.union(Backends::METAL), false),
    (Backends::VULKAN, false),
    (Backends::GL, false),
    (Backends::all(), true),
];

/// A card that fails within this time is not used again.
const SOON: Duration = Duration::from_secs(30);

/// Interface, name and place of a graphics card.
type Card = (Backend, String, String);

fn name(info: &AdapterInfo) -> Card {
    (info.backend, info.name.clone(), info.device_pci_bus_id.clone())
}

/// What stays when the window is opened again.
struct Kept {
    app: RefCell<App>,
    size: Cell<Vec2>,
    maximized: Cell<bool>,
}

struct Shown(Rc<Kept>);

impl eframe::App for Shown {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let (size, maximized) = ui.ctx().input(|i| (i.viewport().inner_rect.map(|r| r.size()), i.viewport().maximized));
        if let Some(maximized) = maximized {
            self.0.maximized.set(maximized);
        }
        if let Some(size) = size.filter(|_| maximized != Some(true)) {
            self.0.size.set(size);
        }
        self.0.app.borrow_mut().ui(ui, frame);
    }
}

/// Opens the window and waits until the user closes it. If the graphics card stops working, the
/// window opens again with everything it has shown, on another card if this one fails at once.
pub fn run(options: Options) -> Result<(), String> {
    let kept = Rc::new(Kept {
        app: RefCell::new(App::closed(options)),
        size: Cell::new(vec2(1320.0, 840.0)),
        maximized: Cell::new(false),
    });
    // WGPU_BACKEND (dx12, vulkan or gl) allows only this interface
    let interfaces = Backends::from_env().map_or(INTERFACES.to_vec(), |own| vec![(own, true)]);
    let mut failed = Vec::new();
    let mut reason = None;
    for (backends, processor) in interfaces {
        loop {
            let opened = Instant::now();
            let Err((card, error)) = open(&kept, backends, processor, &failed) else { return Ok(()) };
            match card {
                // nothing is left that has this interface
                None => {
                    reason.get_or_insert(error);
                    break;
                }
                Some(card) if opened.elapsed() < SOON => {
                    failed.push(card);
                    reason = Some(error);
                }
                Some(_) => {}
            }
        }
    }
    Err(reason.unwrap_or_default())
}

/// Shows the window until it gets closed. If something fails, returns the reason and the card that
/// was in use, if there was one.
fn open(kept: &Rc<Kept>, backends: Backends, processor: bool, failed: &[Card]) -> Result<(), (Option<Card>, String)> {
    let used: Arc<Mutex<Option<Card>>> = Arc::default();
    let mut options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Focus Stack Studio 焦點堆疊工作室")
            .with_icon(icon())
            .with_inner_size(kept.size.get())
            .with_min_inner_size([960.0, 620.0])
            .with_maximized(kept.maximized.get()),
        ..Default::default()
    };
    if let WgpuSetup::CreateNew(setup) = &mut options.wgpu_options.wgpu_setup {
        let (used, failed) = (used.clone(), failed.to_vec());
        setup.instance_descriptor.backends = backends;
        setup.native_adapter_selector = Some(Arc::new(move |cards: &[Adapter], surface: Option<&Surface<'_>>| {
            let usable = |(info, card): &(AdapterInfo, &Adapter)| {
                (processor || info.device_type != DeviceType::Cpu)
                    && !failed.contains(&name(info))
                    && surface.is_none_or(|s| card.is_surface_supported(s))
            };
            let cards = cards.iter().map(|card| (card.get_info(), card)).filter(usable);
            let best = cards.min_by_key(|(info, _)| rank(info.device_type));
            let (info, card) = best.ok_or("沒有可用的顯示卡 (no usable graphics card)")?;
            *used.lock().unwrap() = Some(name(&info));
            Ok(card.clone())
        }));
    }
    // giving back a card that has stopped working can end the program
    let held = RefCell::new(None);
    let closed = catch_unwind(AssertUnwindSafe(|| {
        let create = |cc: &eframe::CreationContext<'_>| {
            held.replace(cc.wgpu_render_state.as_ref().map(|r| (r.device.clone(), r.queue.clone())));
            kept.app.borrow_mut().attach(&cc.egui_ctx);
            Ok(Box::new(Shown(kept.clone())) as Box<dyn eframe::App>)
        };
        eframe::run_native("focus-stack-studio", options, Box::new(create))
    }));
    let reason = match closed {
        Ok(Ok(())) => return Ok(()),
        Ok(Err(e)) => e.to_string(),
        Err(panic) => match panic.downcast::<String>() {
            Ok(text) => *text,
            Err(panic) => panic.downcast_ref::<&str>().map_or("?".into(), |text| text.to_string()),
        },
    };
    std::mem::forget(held);
    let used = used.lock().unwrap().take();
    Err((used, reason))
}

/// The card with the lowest number shows the window. The program calculates its pictures itself and
/// needs little of a card.
fn rank(kind: DeviceType) -> u8 {
    match kind {
        DeviceType::IntegratedGpu => 0,
        DeviceType::DiscreteGpu => 1,
        DeviceType::VirtualGpu | DeviceType::Other => 2,
        DeviceType::Cpu => 3,
    }
}

/// Window icon: three layers behind each other, the middle one is in focus.
pub fn icon() -> egui::IconData {
    const SIZE: usize = 64;
    let mut rgba = Vec::with_capacity(4 * SIZE * SIZE);
    for i in 0..SIZE * SIZE {
        let (x, y) = ((i % SIZE) as f32 + 0.5, (i / SIZE) as f32 + 0.5);
        // how far a place is inside of a flat diamond
        let layer = |cy: f32| 1.0 - (x - 32.0).abs() / 28.0 - (y - cy).abs() / 13.0;
        let mut pixel = [0.0f32; 4];
        let quiet = [150.0, 156.0, 166.0];
        let accent = [look::ACCENT.r(), look::ACCENT.g(), look::ACCENT.b()].map(f32::from);
        for (cy, colour) in [(47.0, quiet), (32.0, accent), (17.0, quiet)] {
            let cover = (layer(cy) * 11.0 + 0.5).clamp(0.0, 1.0);
            // a gap around every layer that lies in front
            let gap = (layer(cy) * 11.0 + 3.0).clamp(0.0, 1.0);
            pixel[3] = pixel[3] * (1.0 - gap) + cover;
            if cover > 0.0 {
                pixel[..3].copy_from_slice(&colour);
            }
        }
        rgba.extend([pixel[0] as u8, pixel[1] as u8, pixel[2] as u8, (pixel[3].min(1.0) * 255.0) as u8]);
    }
    egui::IconData { rgba, width: SIZE as u32, height: SIZE as u32 }
}
