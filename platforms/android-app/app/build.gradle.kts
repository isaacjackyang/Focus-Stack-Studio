import org.gradle.api.tasks.Sync

plugins {
    id("com.android.application")
    id("com.chaquo.python")
    id("org.jetbrains.kotlin.android")
}

val sharedWebDir = rootProject.projectDir.resolve("../../web").normalize()
val generatedWebAssetsDir = layout.buildDirectory.dir("generated/focusstack-web-assets")
val sharedPythonBackendDir = rootProject.projectDir.resolve("../..").normalize()
val generatedPythonBackendDir = layout.buildDirectory.dir("generated/focusstack-python-backend")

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

val syncPythonBackendSources by tasks.registering(Sync::class) {
    into(generatedPythonBackendDir)

    from(sharedPythonBackendDir) {
        include("focus_stacking.py")
    }
}

android {
    namespace = "com.focusstack.studio"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.focusstack.studio"
        minSdk = 26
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
    }
}

chaquopy {
    defaultConfig {
        version = "3.10"
        buildPython("C:/Users/USER/AppData/Local/Programs/Python/Python310/python.exe")
        pip {
            install("numpy")
            install("opencv-python-headless")
        }
    }

    sourceSets {
        getByName("main") {
            srcDir(generatedPythonBackendDir)
        }
    }
}

tasks.named("preBuild").configure {
    dependsOn(syncWebAssets)
    dependsOn(syncPythonBackendSources)
}

tasks.matching { it.name.contains("PythonSources") }.configureEach {
    dependsOn(syncPythonBackendSources)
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
