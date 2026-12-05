"""
Medical Image Preprocessor:
Robustly parses and standardizes multiple medical imaging modalities:
- DICOM (.dcm) files with RescaleSlope and RescaleIntercept
- NIfTI (.nii, .nii.gz) volumetric neuroimaging files
- Jun Cheng Figshare (.mat) MATLAB files
- Standard radiological exports (.png, .jpg, .jpeg)
"""
import gzip
import io
import os
import struct
import tempfile
import numpy as np
import cv2
from PIL import Image

try:
    import pydicom
except ImportError:
    pydicom = None

try:
    import nibabel as nib
except ImportError:
    nib = None

try:
    import h5py
except ImportError:
    h5py = None

try:
    from scipy.io import loadmat
except ImportError:
    loadmat = None


class MedicalImagePreprocessor:
    """Standardizes input medical images into calibrated 2D intensity matrices."""

    def __init__(self, target_size=(256, 256), normalize_method="minmax"):
        self.target_size = target_size
        self.normalize_method = normalize_method

    @staticmethod
    def _to_luminance_2d(arr: np.ndarray) -> np.ndarray:
        """Reduces an RGB/RGBA 2D slice (H, W, 3/4) to grayscale luminance."""
        return (
            0.2989 * arr[:, :, 0] + 0.5870 * arr[:, :, 1] + 0.1140 * arr[:, :, 2]
        ).astype(np.float32)

    @staticmethod
    def _select_near_center_slice(volume: np.ndarray, axial_last: bool = True) -> np.ndarray:
        """Selects the center slice if non-empty, else the nearest non-empty slice to center."""
        total = volume.shape[2] if axial_last else volume.shape[0]
        if total <= 0:
            raise ValueError("Volumetric image contains zero slices.")
        mid = total // 2
        get_sl = (lambda i: volume[:, :, i]) if axial_last else (lambda i: volume[i, :, :])
        mid_slice = get_sl(mid)
        if np.ptp(mid_slice) > 1e-6:
            return mid_slice.astype(np.float32)

        best_idx = mid
        best_dist = total + 1
        best_energy = -1.0
        for idx in range(total):
            sl = get_sl(idx)
            if np.ptp(sl) > 1e-6:
                dist = abs(idx - mid)
                energy = float(np.sum(np.abs(sl)))
                if dist < best_dist or (dist == best_dist and energy > best_energy):
                    best_idx = idx
                    best_dist = dist
                    best_energy = energy
        return get_sl(best_idx).astype(np.float32)

    @staticmethod
    def _nifti_temp_suffix(file_bytes: bytes) -> str:
        """Detects gzip-compressed .nii.gz vs uncompressed .nii via magic bytes."""
        return ".nii.gz" if len(file_bytes) >= 2 and file_bytes[:2] == b"\x1f\x8b" else ".nii"

    @staticmethod
    def _parse_nifti1_bytes(raw_bytes: bytes) -> np.ndarray:
        """Pure-Python NIfTI-1 (.nii / .nii.gz) fallback parser when nibabel is unavailable."""
        data_bytes = raw_bytes
        if len(data_bytes) >= 2 and data_bytes[:2] == b"\x1f\x8b":
            data_bytes = gzip.decompress(data_bytes)
        if len(data_bytes) < 348:
            raise ValueError("NIfTI buffer shorter than 348-byte NIfTI-1 header.")

        if struct.unpack("<i", data_bytes[0:4])[0] == 348:
            endian = "<"
        elif struct.unpack(">i", data_bytes[0:4])[0] == 348:
            endian = ">"
        else:
            raise ValueError("Invalid NIfTI-1 header size (expected 348).")

        dims = struct.unpack(f"{endian}8h", data_bytes[40:56])
        ndim = dims[0]
        if ndim < 2 or ndim > 7:
            raise ValueError(f"Unsupported NIfTI ndim={ndim}.")
        shape = tuple(int(d) for d in dims[1 : 1 + ndim])
        if any(d <= 0 for d in shape):
            raise ValueError(f"Invalid NIfTI shape={shape}.")

        datatype = struct.unpack(f"{endian}h", data_bytes[70:72])[0]
        dtype_map = {
            2: "u1",
            4: f"{endian}i2",
            8: f"{endian}i4",
            16: f"{endian}f4",
            64: f"{endian}f8",
            256: "i1",
            512: f"{endian}u2",
            768: f"{endian}u4",
        }
        if datatype not in dtype_map:
            raise ValueError(f"Unsupported NIfTI datatype code: {datatype}.")
        np_dtype = np.dtype(dtype_map[datatype])

        vox_offset = int(struct.unpack(f"{endian}f", data_bytes[108:112])[0])
        if vox_offset < 348:
            vox_offset = 352
        scl_slope, scl_inter = struct.unpack(f"{endian}2f", data_bytes[112:120])

        n_vox = int(np.prod(shape))
        expected_bytes = n_vox * np_dtype.itemsize
        if len(data_bytes) < vox_offset + expected_bytes:
            raise ValueError("Truncated NIfTI voxel payload.")

        arr = np.frombuffer(data_bytes, dtype=np_dtype, count=n_vox, offset=vox_offset)
        arr = np.reshape(arr, shape, order="F").astype(np.float32)
        if np.isfinite(scl_slope) and scl_slope != 0.0:
            inter = float(scl_inter) if np.isfinite(scl_inter) else 0.0
            arr = arr * float(scl_slope) + inter
        return arr

    def _load_nifti_array(self, file_source) -> np.ndarray:
        """Loads raw NIfTI array from path or bytes, supporting .nii and .nii.gz."""
        if isinstance(file_source, bytes) and len(file_source) == 0:
            raise ValueError("Empty NIfTI buffer.")

        if nib is None:
            try:
                if isinstance(file_source, bytes):
                    data = self._parse_nifti1_bytes(file_source)
                else:
                    with open(file_source, "rb") as f:
                        data = self._parse_nifti1_bytes(f.read())
            except ValueError:
                raise
            except Exception as exc:
                raise ValueError(f"Invalid or corrupt NIfTI input: {exc}") from exc
        elif isinstance(file_source, bytes):
            suffix = self._nifti_temp_suffix(file_source)
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(file_source)
                tmp_path = tmp.name
            try:
                nii = nib.load(tmp_path)
                data = nii.get_fdata().astype(np.float32)
            except Exception as exc:
                raise ValueError(f"Invalid or corrupt NIfTI buffer: {exc}") from exc
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            try:
                nii = nib.load(file_source)
                data = nii.get_fdata().astype(np.float32)
            except Exception as exc:
                raise ValueError(f"Invalid or corrupt NIfTI file '{file_source}': {exc}") from exc

        while data.ndim > 3:
            data = data[..., 0]
        if data.ndim == 3 and data.shape[2] == 1:
            data = data[:, :, 0]
        if data.ndim < 2:
            raise ValueError(f"Unsupported NIfTI dimensions: {data.shape}")
        return data

    def load_dicom(self, file_source):
        """Loads a DICOM file from file path or bytes buffer."""
        if pydicom is None:
            raise ImportError("pydicom is required to parse .dcm files.")
        if isinstance(file_source, bytes):
            if len(file_source) == 0:
                raise ValueError("Empty DICOM buffer.")
            try:
                ds = pydicom.dcmread(io.BytesIO(file_source))
                pixel_array = ds.pixel_array.astype(np.float32)
            except Exception as exc:
                raise ValueError(f"Invalid or corrupt DICOM buffer: {exc}") from exc
        else:
            try:
                ds = pydicom.dcmread(file_source)
                pixel_array = ds.pixel_array.astype(np.float32)
            except Exception as exc:
                raise ValueError(f"Invalid or corrupt DICOM file '{file_source}': {exc}") from exc

        # Handle 4D multi-frame RGB (N, H, W, 3/4) or 3D RGB / multi-frame (N, H, W)
        if pixel_array.ndim == 4:
            if pixel_array.shape[-1] in (3, 4):
                frames = np.stack([self._to_luminance_2d(f) for f in pixel_array], axis=0)
                pixel_array = self._select_near_center_slice(frames, axial_last=False)
            else:
                pixel_array = self._select_near_center_slice(pixel_array[..., 0], axial_last=False)
        elif pixel_array.ndim == 3:
            if pixel_array.shape[2] in (3, 4):
                pixel_array = self._to_luminance_2d(pixel_array)
            else:
                pixel_array = self._select_near_center_slice(pixel_array, axial_last=False)
        elif pixel_array.ndim != 2:
            raise ValueError(f"Unsupported DICOM pixel array dimensions: {pixel_array.shape}")

        slope = getattr(ds, "RescaleSlope", 1.0)
        intercept = getattr(ds, "RescaleIntercept", 0.0)
        pixel_array = pixel_array * float(slope) + float(intercept)
        return pixel_array.astype(np.float32)

    def load_nifti(self, file_source, slice_idx=None):
        """Loads a NIfTI volume from path or bytes and extracts an axial slice."""
        data = self._load_nifti_array(file_source)
        if data.ndim == 2:
            return data.astype(np.float32)

        if slice_idx is not None:
            idx = max(0, min(int(slice_idx), data.shape[2] - 1))
            return data[:, :, idx].astype(np.float32)
        return self._select_near_center_slice(data, axial_last=True)

    def load_raw_slices(self, file_source, filename="scan.jpg", max_slices=16):
        """Returns up to `max_slices` raw native-resolution 2D float32 slices for 3D volumes."""
        lower = (filename or "").lower()
        if lower.endswith((".nii", ".nii.gz")):
            data = self._load_nifti_array(file_source)
            if data.ndim == 2:
                return [data.astype(np.float32)]
            total = data.shape[2]
            indices = np.linspace(0, total - 1, min(max_slices, total), dtype=int)
            slices = [data[:, :, int(i)].astype(np.float32) for i in dict.fromkeys(indices)]
            non_empty = [sl for sl in slices if np.ptp(sl) > 1e-6]
            return non_empty if non_empty else [self._select_near_center_slice(data, axial_last=True)]

        if lower.endswith(".dcm"):
            if pydicom is None:
                raise ImportError("pydicom is required to parse .dcm files.")
            if isinstance(file_source, bytes) and len(file_source) == 0:
                raise ValueError("Empty DICOM buffer.")
            try:
                ds = pydicom.dcmread(io.BytesIO(file_source) if isinstance(file_source, bytes) else file_source)
                arr = ds.pixel_array.astype(np.float32)
            except Exception as exc:
                raise ValueError(f"Invalid or corrupt DICOM file: {exc}") from exc

            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            if arr.ndim == 4 and arr.shape[-1] in (3, 4):
                arr = np.stack([self._to_luminance_2d(f) for f in arr], axis=0)
            if arr.ndim == 3 and arr.shape[2] not in (3, 4) and arr.shape[0] > 1:
                total = arr.shape[0]
                indices = np.linspace(0, total - 1, min(max_slices, total), dtype=int)
                slices = [(arr[int(i)] * slope + intercept).astype(np.float32) for i in dict.fromkeys(indices)]
                non_empty = [sl for sl in slices if np.ptp(sl) > 1e-6]
                return non_empty if non_empty else [self.load_dicom(file_source)]
            return [self.load_dicom(file_source)]

        if lower.endswith(".mat"):
            img, _, _, _ = self.load_mat(file_source)
            return [img]

        return [self.load_standard_image(file_source)]

    def extract_slice_strip(self, file_source, filename=None, max_slices=24):
        """Extracts evenly spaced axial uint8 slices from 3D NIfTI or multi-frame DICOM."""
        lower = (filename or "").lower()
        volume = None
        axial_last = True

        if lower.endswith((".nii", ".nii.gz")):
            data = self._load_nifti_array(file_source)
            if data.ndim == 3 and data.shape[2] > 1:
                volume = data
                axial_last = True
        elif lower.endswith(".dcm") and pydicom is not None:
            ds = pydicom.dcmread(io.BytesIO(file_source) if isinstance(file_source, bytes) else file_source)
            arr = ds.pixel_array.astype(np.float32)
            if arr.ndim == 4 and arr.shape[-1] in (3, 4):
                arr = np.stack([self._to_luminance_2d(f) for f in arr], axis=0)
            if arr.ndim == 3 and arr.shape[2] not in (3, 4) and arr.shape[0] > 1:
                volume = arr
                axial_last = False

        if volume is None:
            return []

        total = volume.shape[2] if axial_last else volume.shape[0]
        indices = np.linspace(0, total - 1, min(max_slices, total), dtype=int)
        slices = []
        for idx in indices:
            sl = volume[:, :, idx] if axial_last else volume[idx, :, :]
            smin, smax = float(np.min(sl)), float(np.max(sl))
            norm = ((sl - smin) / (smax - smin) * 255.0) if smax > smin else np.zeros_like(sl)
            u8 = cv2.resize(norm.astype(np.uint8), (192, 192), interpolation=cv2.INTER_AREA)
            slices.append(u8)
        return slices

    def load_mat(self, file_source):
        """
        Parses Jun Cheng Figshare .mat format.
        Returns:
            image (np.ndarray), mask (np.ndarray), label (int), patient_id (str)
        """
        if isinstance(file_source, bytes):
            if len(file_source) == 0:
                raise ValueError("Empty .mat buffer.")
            with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
                tmp.write(file_source)
                tmp_path = tmp.name
            try:
                return self._parse_mat_file(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            return self._parse_mat_file(file_source)

    def _parse_mat_file(self, file_path):
        """Internal parser supporting both HDF5 (v7.3) and legacy MAT formats."""
        if h5py is None and loadmat is None:
            raise RuntimeError("Neither h5py nor scipy.io.loadmat is available to parse .mat files.")

        last_err = None
        # Try h5py first (MATLAB v7.3)
        if h5py is not None:
            try:
                with h5py.File(file_path, "r") as f:
                    cjdata = f["cjdata"]
                    image = np.array(cjdata["image"], dtype=np.float32)
                    mask = np.array(cjdata["tumorMask"], dtype=np.uint8)
                    label = int(np.atleast_1d(np.array(cjdata["label"])).ravel()[0])
                    pid_data = cjdata.get("PID", None)
                    if pid_data is not None:
                        pid_arr = np.atleast_1d(np.array(pid_data)).ravel()
                        pid = "".join(chr(int(c)) for c in pid_arr if int(c) > 0)
                        if not pid:
                            pid = os.path.basename(file_path).split(".")[0]
                    else:
                        pid = os.path.basename(file_path).split(".")[0]
                    return image, mask, label, pid
            except Exception as exc:
                last_err = exc

        # Fallback to scipy.io.loadmat
        if loadmat is not None:
            try:
                mat = loadmat(file_path)
                cjdata = mat["cjdata"]
                image = np.squeeze(cjdata["image"][0, 0]).astype(np.float32)
                mask = np.squeeze(cjdata["tumorMask"][0, 0]).astype(np.uint8)
                label = int(np.atleast_1d(cjdata["label"][0, 0]).ravel()[0])
                if "PID" in cjdata.dtype.names:
                    pid_raw = np.atleast_1d(cjdata["PID"][0, 0]).ravel()
                    if pid_raw.dtype.kind in ("U", "S"):
                        pid = "".join(str(x) for x in pid_raw).strip()
                    else:
                        pid = "".join(chr(int(x)) for x in pid_raw if int(x) > 0).strip()
                    if not pid:
                        pid = os.path.basename(file_path).split(".")[0]
                else:
                    pid = os.path.basename(file_path).split(".")[0]
                return image, mask, label, pid
            except Exception as exc:
                last_err = exc

        raise ValueError(f"Invalid or corrupt .mat file: {last_err}")

    def load_standard_image(self, file_source):
        """Loads PNG, JPG, or BMP into grayscale float array."""
        if isinstance(file_source, bytes) and len(file_source) == 0:
            raise ValueError("Empty image buffer.")
        try:
            if isinstance(file_source, bytes):
                img = Image.open(io.BytesIO(file_source)).convert("L")
            else:
                img = Image.open(file_source).convert("L")
            return np.array(img, dtype=np.float32)
        except Exception as exc:
            raise ValueError(f"Invalid or corrupt image file: {exc}") from exc

    def normalize(self, image):
        """Applies robust min-max or z-score normalization."""
        if self.normalize_method == "minmax":
            p_min, p_max = np.min(image), np.max(image)
            if p_max > p_min:
                return (image - p_min) / (p_max - p_min)
            return np.zeros_like(image)
        elif self.normalize_method == "zscore":
            mean, std = np.mean(image), np.std(image)
            if std > 1e-6:
                return (image - mean) / std
            return np.zeros_like(image)
        return image

    def preprocess(self, file_source, filename="scan.jpg"):
        """
        Unified preprocessing pipeline:
        Reads file -> Extracts 2D array -> Normalizes -> Resizes to target size.
        Returns:
            preprocessed_image: float32 ndarray of shape (H, W), values in [0, 1]
        """
        if isinstance(file_source, bytes) and len(file_source) == 0:
            raise ValueError("Empty scan buffer.")

        lower = (filename or "scan.jpg").lower()
        if lower.endswith(".dcm"):
            raw = self.load_dicom(file_source)
        elif lower.endswith((".nii", ".nii.gz")):
            raw = self.load_nifti(file_source)
        elif lower.endswith(".mat"):
            raw, _, _, _ = self.load_mat(file_source)
        else:
            raw = self.load_standard_image(file_source)

        if raw is None or raw.ndim != 2 or raw.size == 0:
            raise ValueError(f"Decoded image for '{filename}' is empty or has invalid shape.")

        normalized = self.normalize(raw)
        resized = cv2.resize(normalized, self.target_size, interpolation=cv2.INTER_LINEAR)
        return resized.astype(np.float32)
