import java.util.Properties

plugins {
    id("com.android.application")
}

// Release signing: kept entirely out of git (see .gitignore) -- the actual keystore file and
// its passwords live in keystore.properties (repo root) and keystore/sightsync-release.jks,
// neither of which is ever committed. Debug builds and CI/compile-only runs that lack this file
// simply don't get a release signingConfig; `assembleRelease` would then fail loudly rather than
// silently falling back to a debug-signed "release" build.
val keystorePropertiesFile = rootProject.file("keystore.properties")
val keystoreProperties = Properties().apply {
    if (keystorePropertiesFile.exists()) {
        keystorePropertiesFile.inputStream().use { load(it) }
    }
}

android {
    namespace = "com.sightsync.app"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.sightsync.app"
        minSdk = 24
        targetSdk = 35
        versionCode = 5
        versionName = "1.1.0"
    }

    signingConfigs {
        if (keystorePropertiesFile.exists()) {
            create("release") {
                storeFile = rootProject.file(keystoreProperties.getProperty("storeFile"))
                storePassword = keystoreProperties.getProperty("storePassword")
                keyAlias = keystoreProperties.getProperty("keyAlias")
                keyPassword = keystoreProperties.getProperty("keyPassword")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (keystorePropertiesFile.exists()) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_21
        targetCompatibility = JavaVersion.VERSION_21
    }

    kotlin {
        jvmToolchain(21)
    }

    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")
    implementation("androidx.activity:activity-ktx:1.9.3")

    implementation("androidx.camera:camera-core:1.3.4")
    implementation("androidx.camera:camera-camera2:1.3.4")
    implementation("androidx.camera:camera-lifecycle:1.3.4")
    implementation("androidx.camera:camera-view:1.3.4")

    // tensorflow-lite and tensorflow-lite-gpu both transitively pull tensorflow-lite-api; letting
    // Gradle resolve it independently via each parent causes a "Cannot access class
    // 'Interpreter.Options'" compile error (a known TFLite+AGP interaction). Pinning it as an
    // explicit direct dependency at the same version forces one unambiguous resolution.
    implementation("org.tensorflow:tensorflow-lite-api:2.16.1")
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
    implementation("org.tensorflow:tensorflow-lite-gpu:2.16.1")
    // tensorflow-lite-gpu's own GpuDelegate.Options extends GpuDelegateFactory.Options, which
    // lives in this separate API artifact -- not bundled in tensorflow-lite-gpu itself, and not
    // pulled in transitively by it either, hence "Cannot access class 'Options'" without this.
    implementation("org.tensorflow:tensorflow-lite-gpu-api:2.16.1")

    implementation("com.google.ar:core:1.56.0")

    // Phase 9 stretch goal: on-device (no cloud, no network) text recognition for signage reading.
    implementation("com.google.mlkit:text-recognition:16.0.1")
}
