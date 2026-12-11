
import shutil

from pathlib import Path
from threading import RLock

import cv2

from kivy.utils import platform


BASE_DIR = Path(__file__).resolve().parents[1]


class AndroidOCRService:

    def __init__(self, language="eng"):

        if platform != "android":

            raise RuntimeError(
                "Android OCR requires an Android device."
            )

        if language != "eng":

            raise ValueError(
                "Only English OCR is currently supported."
            )

        from jnius import autoclass

        self.language = language

        self.lock = RLock()

        self.tess = None

        self.JavaFile = autoclass(
            "java.io.File"
        )

        PythonActivity = autoclass(
            "org.kivy.android.PythonActivity"
        )

        self.activity = PythonActivity.mActivity

        self.TessBaseAPI = autoclass(
            "com.googlecode.tesseract.android.TessBaseAPI"
        )

        self.data_directory = (
            Path(
                str(
                    self.activity
                    .getFilesDir()
                    .getAbsolutePath()
                )
            )
            / "tesseract"
        )

        self.tessdata_directory = (
            self.data_directory / "tessdata"
        )

        self.cache_directory = (
            Path(
                str(
                    self.activity
                    .getCacheDir()
                    .getAbsolutePath()
                )
            )
            / "ocr"
        )

        self.prepare_language_data()

        self.initialize_engine()

    # ======================================
    # PREPARE LANGUAGE DATA
    # ======================================

    def prepare_language_data(self):

        self.tessdata_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.cache_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        source = (
            BASE_DIR
            / "assets"
            / "tessdata"
            / f"{self.language}.traineddata"
        )

        destination = (
            self.tessdata_directory
            / f"{self.language}.traineddata"
        )

        if not source.is_file():

            raise FileNotFoundError(
                f"OCR language data missing: {source}"
            )

        if (
            not destination.exists()
            or destination.stat().st_size
            != source.stat().st_size
        ):

            temporary = destination.with_suffix(
                ".tmp"
            )

            shutil.copyfile(
                source,
                temporary
            )

            temporary.replace(
                destination
            )

        print(
            "[ANDROID OCR] Language data ready:",
            destination,
            flush=True
        )

    # ======================================
    # INITIALIZE TESSERACT
    # ======================================

    def initialize_engine(self):

        self.tess = self.TessBaseAPI()

        try:

            initialized = self.tess.init(
                str(self.data_directory) + "/",
                self.language
            )

            if not initialized:

                raise RuntimeError(
                    "Tesseract initialization failed."
                )

        except Exception:

            self.close()

            raise

        print(
            "[ANDROID OCR] Tesseract initialized.",
            flush=True
        )

    # ======================================
    # PREPROCESS IMAGE
    # ======================================

    def preprocess_image(self, image_path):

        image = cv2.imread(
            str(image_path)
        )

        if image is None:

            raise ValueError(
                "Unable to read OCR image."
            )

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        if height < 100:

            scale = 100 / height

            gray = cv2.resize(
                gray,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        gray = cv2.medianBlur(
            gray,
            3
        )

        _, binary = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY
            + cv2.THRESH_OTSU
        )

        binary = cv2.copyMakeBorder(
            binary,
            15,
            15,
            15,
            15,
            cv2.BORDER_CONSTANT,
            value=255
        )

        return binary

    # ======================================
    # RECOGNIZE IMAGE
    # ======================================

    def recognize_image(
        self,
        image_path,
        psm=7,
        preprocess=True
    ):

        from uuid import uuid4

        image_path = Path(image_path)

        if not image_path.is_file():

            raise FileNotFoundError(
                str(image_path)
            )

        temporary_path = None

        with self.lock:

            if self.tess is None:

                raise RuntimeError(
                    "OCR engine is closed."
                )

            try:

                working_path = image_path

                if preprocess:

                    processed = (
                        self.preprocess_image(
                            image_path
                        )
                    )

                    temporary_path = (
                        self.cache_directory
                        / f"{uuid4().hex}.png"
                    )

                    saved = cv2.imwrite(
                        str(temporary_path),
                        processed
                    )

                    if not saved:

                        raise RuntimeError(
                            "Unable to save OCR image."
                        )

                    working_path = temporary_path

                self.tess.setPageSegMode(
                    int(psm)
                )

                self.tess.setImage(
                    self.JavaFile(
                        str(
                            working_path.resolve()
                        )
                    )
                )

                result = self.tess.getUTF8Text()

                confidence = int(
                    self.tess.meanConfidence()
                )

                text = (
                    str(result).strip()
                    if result is not None
                    else ""
                )

                return {
                    "text": text,
                    "confidence": confidence
                }

            finally:

                try:

                    self.tess.clear()

                finally:

                    if temporary_path is not None:

                        temporary_path.unlink(
                            missing_ok=True
                        )

    # ======================================
    # RECOGNIZE TABLE CELL
    # ======================================

    def recognize_cell(self, image_path):

        result = self.recognize_image(
            image_path,
            psm=7,
            preprocess=True
        )

        return " ".join(
            result["text"].split()
        )

    # ======================================
    # RELEASE NATIVE RESOURCES
    # ======================================

    def close(self):

        with self.lock:

            if self.tess is not None:

                engine = self.tess

                self.tess = None

                engine.recycle()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        self.close()
