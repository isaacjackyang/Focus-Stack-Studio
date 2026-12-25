# VS Code 編譯 Android App

這份文件是給目前這個專案用的，目標是在 Windows + VS Code 下把 Android Route B 專案編譯成 APK。

## 先決條件

你至少要有下面幾樣：

1. `JDK 17`
2. `Android SDK`，含 `NDK 29.0.14206865`（版本寫在 `app/build.gradle.kts` 的 `ndkVersion`）
3. `Gradle`
4. `Rust` 1.94 以上，以及手機的編譯目標：

```powershell
rustup target add aarch64-linux-android
```

不再需要 Python。`assembleDebug` 會自動編譯 `rust/android` 並放進 APK。

目前這個專案還沒有 `gradlew.bat`，所以第一次建置前，必須先有系統層級的 `gradle` 可用，或用 Android Studio 幫你產生 wrapper。

## 建議安裝方式

最省事的是：

1. 安裝 Android Studio
2. 讓它幫你安裝 Android SDK 與 Build Tools
3. 安裝 JDK 17
4. 安裝 Gradle，或在這個專案資料夾執行 `gradle wrapper`

之後你就可以主要在 VS Code 裡工作，只把 Android Studio 當 SDK 安裝器。

## 專案位置

Android 專案根目錄是：

`C:\Users\USER\Focus Stacking\platforms\android-app`

## 第一次設定

### 1. 建立 `local.properties`

在 [platforms/android-app/local.properties](/C:/Users/USER/Focus%20Stacking/platforms/android-app/local.properties) 建立這個檔案：

```properties
sdk.dir=C:\\Users\\USER\\AppData\\Local\\Android\\Sdk
```

如果你的 Android SDK 不在這個位置，就改成你的實際路徑。

### 2. 確認 Java

在 VS Code 終端機執行：

```powershell
java -version
```

應該要看到 JDK 17。

### 3. 確認 Gradle

```powershell
gradle -v
```

如果這裡失敗，表示你還沒有安裝 Gradle，或 PATH 沒設好。

### 4. 產生 Gradle Wrapper

第一次建議在 Android 專案根目錄執行：

```powershell
cd "C:\Users\USER\Focus Stacking\platforms\android-app"
gradle wrapper
```

成功之後，專案裡會出現：

- `gradlew`
- `gradlew.bat`
- `gradle/wrapper/...`

之後就不用再依賴系統安裝的 `gradle`，直接用 `gradlew.bat` 即可。

## 在 VS Code 編譯 Debug APK

進入 Android 專案目錄：

```powershell
cd "C:\Users\USER\Focus Stacking\platforms\android-app"
```

如果你已經有 wrapper：

```powershell
.\gradlew.bat assembleDebug
```

如果你還沒有 wrapper，但有系統 gradle：

```powershell
gradle assembleDebug
```

## 輸出位置

編譯成功後，APK 通常會在這裡：

[platforms/android-app/app/build/outputs/apk/debug/app-debug.apk](/C:/Users/USER/Focus%20Stacking/platforms/android-app/app/build/outputs/apk/debug/app-debug.apk)

## 常見問題

### `java` 找不到

表示 JDK 沒裝好，或 `JAVA_HOME` / `PATH` 沒設好。

### `gradle` 找不到

表示你還沒安裝 Gradle，或還沒產生 `gradlew.bat`。

### `SDK location not found`

表示 [platforms/android-app/local.properties](/C:/Users/USER/Focus%20Stacking/platforms/android-app/local.properties) 沒有設定好 `sdk.dir`。

### `linker ... not found` 或找不到 `aarch64-linux-android26-clang`

表示 NDK 沒裝，或版本和 `ndkVersion` 不同。用 SDK Manager 安裝該版本，或改成你已安裝的版本。

### `can't find crate for core`

表示還沒執行 `rustup target add aarch64-linux-android`。

### `licenses not accepted`

表示 Android SDK license 還沒接受。通常用 Android Studio 開一次 SDK Manager，或用 `sdkmanager --licenses` 處理。

## 建議的 VS Code 工作流程

1. 用 VS Code 開 [platforms/android-app](/C:/Users/USER/Focus%20Stacking/platforms/android-app)
2. 在 VS Code 終端機跑 `.\gradlew.bat assembleDebug`
3. 如果要真機測試，可再接 `installDebug`

```powershell
.\gradlew.bat installDebug
```

前提是手機已開啟 USB 偵錯，且 `adb devices` 看得到裝置。
