plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}
android {
    namespace = "com.example.facestudio"
    compileSdk = 35
    defaultConfig {
        applicationId = "com.example.facestudio"
        minSdk = 29; targetSdk = 35; versionCode = 26; versionName = "5.5"
        ndk { abiFilters += "arm64-v8a" } // phones only: drops x86/32-bit copies of OpenCV and MediaPipe
    }
    // A fixed key kept in the repo, so every build installs on the phone and updates the last one.
    // shortcut: not a secret, fine for a sideloaded personal app; use a private key in CI secrets before any store release.
    signingConfigs {
        create("phone") { storeFile = file("facestudio.keystore"); storePassword = "android"; keyAlias = "facestudio"; keyPassword = "android" }
    }
    buildTypes {
        release {
            signingConfig = signingConfigs.getByName("phone")
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
        }
    }
    packaging { jniLibs { useLegacyPackaging = true; pickFirsts += setOf("**/libc++_shared.so") } } // compressed native libs: smaller download, same speed
    buildFeatures { compose = true }
    lint { checkReleaseBuilds = false } // AGP 8.7 lint crashes on Kotlin 2.3 metadata (needed by LiteRT)
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    androidResources { noCompress += listOf("tflite", "task") }
}
dependencies {
    implementation(platform("androidx.compose:compose-bom:2024.12.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("com.google.mediapipe:tasks-vision:0.10.14")
    implementation("org.opencv:opencv:4.10.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    implementation("com.google.ai.edge.litert:litert:2.1.5")
    implementation(project(":sdcpp"))
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.17.1") // 0.18+ ships Java 25 bytecode, too new for AGP 8.7
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    testImplementation("junit:junit:4.13.2")
}
kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }
