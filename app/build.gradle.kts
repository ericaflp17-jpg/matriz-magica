plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("com.chaquo.python")
}

android {
    namespace = "br.com.matrizmagica.offline"
    compileSdk = 35

    defaultConfig {
        applicationId = "br.com.matrizmagica.offline"
        minSdk = 24
        targetSdk = 35
        versionCode = 1
        versionName = "1.1.0-offline"
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }
}

chaquopy {
    defaultConfig {
        version = "3.11"
        pip {
            install("numpy")
            install("Pillow")
            install("pyembroidery")
            install("opencv-python")
            install("scikit-image")
        }
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.16.0")
    implementation("androidx.activity:activity-ktx:1.10.1")
}
