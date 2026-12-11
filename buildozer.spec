
[app]

# ==========================================
# APPLICATION INFORMATION
# ==========================================

title = TableScan

package.name = tablescan

package.domain = org.tablescan

version = 1.0.0


# ==========================================
# SOURCE FILES
# ==========================================

source.dir = .

source.include_exts = py,kv,png,jpg,jpeg,atlas,json,xml,tflite,traineddata,ttf,otf

source.exclude_dirs = venv,.venv,.git,.buildozer,bin,libs,android,training,training_results,sample_images,exports,database,uploads,processed_images,config,__pycache__

source.exclude_patterns = test_*.py,update_*.py,generate_*.py,*.log,*.pyc,*.keras,*.backup,*.tmp


# ==========================================
# PYTHON DEPENDENCIES
# ==========================================

requirements = python3,kivy,pillow,pyjnius,numpy,opencv,openpyxl,et_xmlfile


# ==========================================
# APPLICATION DISPLAY
# ==========================================

orientation = portrait

fullscreen = 0


# ==========================================
# ANDROID CONFIGURATION
# ==========================================

android.api = 35

android.minapi = 29

android.ndk_api = 29

android.archs = arm64-v8a

android.allow_backup = False

android.accept_sdk_license = True

android.enable_androidx = True

android.debug_artifact = apk


# ==========================================
# NATIVE ANDROID LIBRARIES
# ==========================================

android.add_aars = /home/dell/TableScan/libs/tesseract4android.aar

android.gradle_dependencies = androidx.core:core:1.13.1,androidx.annotation:annotation:1.6.0,com.google.ai.edge.litert:litert:1.4.2


# ==========================================
# FILE PROVIDER CONFIGURATION
# ==========================================

android.add_resources = /home/dell/TableScan/android/res/xml/file_paths.xml:xml/file_paths.xml

android.extra_manifest_application_arguments =


# ==========================================
# SDK AND NDK
# ==========================================

android.sdk_path = /home/dell/.buildozer/android/platform/android-sdk

android.ndk_path = /home/dell/.buildozer/android/platform/android-ndk-r28c


# ==========================================
# PYTHON FOR ANDROID
# ==========================================

p4a.bootstrap = sdl2

p4a.source_dir = /home/dell/android-build-sources/p4a-tablescan-test


# ==========================================
# BUILDOZER SETTINGS
# ==========================================

[buildozer]

log_level = 2

warn_on_root = 1
