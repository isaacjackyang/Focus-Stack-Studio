import org.gradle.api.tasks.Sync
import org.gradle.internal.os.OperatingSystem

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val sharedWebDir = rootProject.projectDir.resolve("../../web").normalize()
val generatedWebAssetsDir = layout.buildDirectory.dir("generated/focusstack-web-assets")
val rustDir = rootProject.projectDir.resolve("../../rust").normalize()
val generatedRustLibsDir = layout.buildDirectory.dir("generated/focusstack-jni")
val oldestAndroid = 26

val syncWebAssets by tasks.registering(Sync::class) {
    into(generatedWebAssetsDir)

    from(sharedWebDir) {
        include("index.html", "manifest.webmanifest", "service-worker.js")
    }

    from(sharedWebDir) {
        include("styles.css", "app.js", "camera-provider.js")
        into("static")
    }

    from(sharedWebDir.resolve("icons")) {
        into("static/icons")
    }
}

// The stacking core is compiled with the Rust toolchain (rustup target add aarch64-linux-android)
// and the linker of the Android NDK. Cargo itself knows what has changed.
val buildRustCore by tasks.registering(Exec::class) {
    val windows = OperatingSystem.current().isWindows
    val system = when {
        windows -> "windows-x86_64"
        OperatingSystem.current().isMacOsX -> "darwin-x86_64"
        else -> "linux-x86_64"
    }
    val ending = if (windows) ".cmd" else ""
    val installed = File(System.getProperty("user.home"), ".cargo/bin/cargo" + if (windows) ".exe" else "")

    outputs.upToDateWhen { false }
    workingDir = rustDir
    doFirst {
        val linker = android.ndkDirectory.resolve(
            "toolchains/llvm/prebuilt/$system/bin/aarch64-linux-android$oldestAndroid-clang$ending",
        )
        environment("CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER", linker.path)
    }
    commandLine(
        if (installed.exists()) installed.path else "cargo",
        "build", "--release", "--locked",
        "--package", "focus-stack-android",
        "--target", "aarch64-linux-android",
    )
}

val syncRustCore by tasks.registering(Sync::class) {
    dependsOn(buildRustCore)
    into(generatedRustLibsDir)
    from(rustDir.resolve("target/aarch64-linux-android/release/libfocus_stack_android.so")) {
        into("arm64-v8a")
    }
}

android {
    namespace = "com.focusstack.studio"
    compileSdk = 35
    ndkVersion = "29.0.14206865"

    defaultConfig {
        applicationId = "com.focusstack.studio"
        minSdk = oldestAndroid
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildFeatures {
        viewBinding = true
    }

    sourceSets.named("main") {
        assets.srcDir(generatedWebAssetsDir)
        jniLibs.srcDir(generatedRustLibsDir)
    }
}

tasks.named("preBuild").configure {
    dependsOn(syncWebAssets)
    dependsOn(syncRustCore)
}

dependencies {
    val cameraxVersion = "1.5.0"

    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.activity:activity-ktx:1.9.2")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.6")
    implementation("androidx.webkit:webkit:1.11.0")
    implementation("androidx.camera:camera-core:$cameraxVersion")
    implementation("androidx.camera:camera-camera2:$cameraxVersion")
    implementation("androidx.camera:camera-lifecycle:$cameraxVersion")
}
