"""Read unsigned microscopy images from bounded original archives."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import stat
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image, UnidentifiedImageError

from .contracts import (array_of, choice, digest, integer, json_object, member_name, number,
                        object_of, position, reference_key, require, text, EvidenceError)


MAX_ARCHIVE_BYTES = 28 * 1024 * 1024
MAX_EXPANDED_BYTES = 140 * 1024 * 1024
MAX_MEMBER_BYTES = 18 * 1024 * 1024
MAX_PIXELS = 650_000
MAX_ROLES = 96
IMAGE_FORMATS = ('PNG', 'TIFF')
CAMERA_TYPES = ('crossed', 'biased', 'stage')
ROLES = ('exposure', 'dark', 'flat', 'support', 'retardance', 'anchor', 'witness', 'label')
FIXTURES = Path(__file__).with_name('fixtures')


@dataclass(frozen=True)
class Exposure:
    id: str
    angle: float
    file: str
    support_file: str
    dark_file: str
    flat_file: str
    exposure_factor: float
    sequence: int
    retinal_wavelength_nm: float | None
    timestamp_ms: float | None

    def public(self):
        return {
            'id': self.id,
            'angle_degrees': self.angle,
            'file': self.file,
            'support_file': self.support_file,
            'dark_file': self.dark_file,
            'flat_file': self.flat_file,
            'exposure_factor': self.exposure_factor,
            'sequence': self.sequence,
            'wavelength_nm': self.retinal_wavelength_nm,
            'timestamp_ms': self.timestamp_ms,
        }


@dataclass(frozen=True)
class Acquisition:
    key: str
    fingerprint: str
    label: str
    synthetic: bool
    microscope: str
    material: str
    shape: tuple[int, int]
    pitch: float
    metadata: dict
    files: dict[str, bytes]
    exposures: tuple[Exposure, ...]
    planes: dict[str, np.ndarray]
    covers: dict[str, np.ndarray]
    witness: dict[str, np.ndarray]
    file_hashes: dict[str, str]

    def bytes_of(self, file):
        key = member_name(file)
        payload = self.files.get(key)
        require(payload is not None, 'The selected file was not supplied in this original.', 404)
        return payload

    def exposure(self, key):
        found = next((entry for entry in self.exposures if entry.id == key), None)
        require(found is not None, 'The selected analyzer exposure was not supplied.', 404)
        return found

    @property
    def rows(self):
        return self.shape[0]

    @property
    def columns(self):
        return self.shape[1]

    def public(self):
        return {
            'id': self.key, 'sha256': self.fingerprint, 'label': self.label,
            'kind': self.microscope, 'material': self.material, 'shape': list(self.shape),
            'synthetic': self.synthetic, 'pixel_pitch_um': self.pitch,
            'angle_convention': self.metadata.get('angle_convention', 'camera zero to right, CCW positive'),
            'exposures': [entry.public() for entry in self.exposures],
            'native_files': [
                {'name': key, 'sha256': fingerprint, 'bytes': len(self.files[key])}
                for key, fingerprint in sorted(self.file_hashes.items())
            ],
            'centers_xy': self.metadata.get('centers_xy', []),
            'ring_radius_px': self.metadata.get('ring_radius_px'),
        }


def read_zip(payload, max_bytes=MAX_ARCHIVE_BYTES, max_files=MAX_ROLES):
    require(isinstance(payload, bytes) and 1 <= len(payload) <= max_bytes,
            'The ZIP is empty or exceeds the supported encoded size limit.', 413)
    try:
        archive = ZipFile(BytesIO(payload))
        with archive:
            entries = archive.infolist()
            require(1 <= len(entries) <= max_files, 'The archive exceeds the native member count.', 413)
            require(sum(item.file_size for item in entries) <= MAX_EXPANDED_BYTES,
                    'The archive exceeds the supported expanded size.', 413)
            files = {}
            for item in entries:
                key = member_name(item.filename)
                require(key not in files, 'The ZIP contains a duplicate member.')
                filetype = (item.external_attr >> 16) & stat.S_IFMT(0xFFFF)
                require(filetype in (0, stat.S_IFREG) and not item.is_dir(),
                        'Only ordinary files can be included in an original observation.')
                require(item.file_size <= MAX_MEMBER_BYTES and not (item.flag_bits & 1),
                        'A native member is too large or is password protected.')
                payload = archive.read(item)
                require(len(payload) == item.file_size, 'A native member does not agree with its recorded size.')
                files[key] = payload
        return files
    except (BadZipFile, NotImplementedError, OSError, RuntimeError) as error:
        raise EvidenceError('Cannot decode the original microscope ZIP.') from error


def write_zip(files):
    out = BytesIO()
    with ZipFile(out, 'w') as archive:
        for path, payload in sorted(files.items()):
            entry = ZipInfo(member_name(path), (2020, 1, 1, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = (stat.S_IFREG | 0o644) << 16
            archive.writestr(entry, payload)
    return out.getvalue()


def plane(payload, label, *, support=False, expected=None):
    try:
        with Image.open(BytesIO(payload)) as image:
            require(image.format in IMAGE_FORMATS, f'{label} must be native grayscale PNG or TIFF.')
            require(getattr(image, 'n_frames', 1) == 1, f'{label} needs one native exposure.')
            width, height = image.size
            require(width >= 4 and height >= 4 and width * height <= MAX_PIXELS,
                    f'{label} is outside the supported native image size.', 413)
            if expected is not None:
                require((height, width) == expected, f'{label} does not share the original detector grid.')
            image.load()
            array = np.asarray(image)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, TypeError) as error:
        if isinstance(error, EvidenceError):
            raise
        raise EvidenceError(f'{label} could not be opened as a native image.') from error
    require(array.ndim == 2 and array.dtype.kind in 'ubi', f'{label} does not contain grayscale detector codes.')
    maximum = int(array.max())
    minimum = int(array.min())
    if support:
        require(minimum >= 0 and set(np.unique(array)).issubset({0, 1, 255, 65535}),
                f'{label} must make a separate binary support observation.')
        data = array > 0
    else:
        require(array.dtype.itemsize >= 2 and minimum >= 0 and maximum <= 65535,
                f'{label} must preserve unsigned 16-bit original samples.')
        data = array.astype(np.uint16, copy=True)
    data.setflags(write=False)
    return data


def legacy_angles(header):
    return [
        {'id': f'angle-{i}', 'angle_degrees': value, 'file': f'angle-{i}.png',
         'support_file': f'angle-{i}-support.png', 'dark_file': 'dark.png', 'flat_file': 'flat.png'}
        for i, value in enumerate(array_of(header.get('angles_degrees'), 'Analyzer angle list', 4, 16))
    ]


def parse_readouts(header, microscope):
    if microscope == 'stage':
        return ()
    settings = header.get('exposures')
    if settings is None:
        settings = legacy_angles(header)
    output = []
    for sequence, raw in enumerate(array_of(settings, 'Independently recorded exposures', 4, 16)):
        entry = object_of(raw, 'Analyzer exposure')
        wavelength = entry.get('wavelength_nm')
        timestamp = entry.get('timestamp_ms')
        output.append(Exposure(
            id=reference_key(entry.get('id'), 'Analyzer exposure ID'),
            angle=number(entry.get('angle_degrees'), 'Recorded analyzer angle', -360, 360),
            file=member_name(entry.get('file')), support_file=member_name(entry.get('support_file')),
            dark_file=member_name(entry.get('dark_file')), flat_file=member_name(entry.get('flat_file')),
            exposure_factor=number(entry.get('exposure_factor', 1.0), 'Relative exposure', 0.05, 64),
            sequence=sequence,
            retinal_wavelength_nm=None if wavelength is None else number(wavelength, 'Wavelength', 350, 950),
            timestamp_ms=None if timestamp is None else number(timestamp, 'Recorded time', 0, 1e12),
        ))
    require(len({item.id for item in output}) == len(output), 'Two exposures have the same identity.')
    require(len({item.file for item in output}) == len(output), 'Each analyzer setting needs its own original file.')
    return tuple(output)


def decode_stage(files, header):
    stage = {}
    for name in ('normal-native.png', 'return-native.png'):
        require(name in files, 'The rotary-stage set needs both original marker frames.')
        stage[name] = plane(files[name], name, expected=next(iter(stage.values())).shape if stage else None)
    height, width = stage['normal-native.png'].shape
    for key in ('source_marker_expected_rounded', 'return_marker_expected_rounded'):
        positions = array_of(header.get(key), 'Stage marker search positions', 3, 64)
        for item in positions:
            position(item, width, height, 'Stage marker search position')
    require(len(header['source_marker_expected_rounded']) == len(header['return_marker_expected_rounded']),
            'Both stage originals need the same list of intended markers.')
    return (height, width), stage


def open_acquisition(payload):
    files = read_zip(payload)
    require('native.json' in files, 'Missing native.json in the original archive.')
    header = json_object(files['native.json'], 'Native capture record')
    microscope = choice(header.get('kind', 'stage'), CAMERA_TYPES, 'Microscope acquisition type')
    label = text(header.get('label', 'Original microscopy capture'), 'Native label')
    material = text(header.get('physical_material', 'Unspecified stage specimen'), 'Actual sample identifier')
    pitch = number(header.get('pixel_pitch_um'), 'Recorded detector pitch in microns', .001, 5000)
    exposures = parse_readouts(header, microscope)
    planes = {}
    covers = {}
    witness = {}
    if microscope == 'stage':
        shape, witness = decode_stage(files, header)
    else:
        width, height = array_of(header.get('native_width_height'), 'Native grid shape', 2, 2)
        shape = (integer(height, 'Native height', 4, 4096), integer(width, 'Native width', 4, 4096))
        require(shape[0] * shape[1] <= MAX_PIXELS, 'The declared native grid is too large.', 413)
        for item in exposures:
            for key in (item.file, item.dark_file, item.flat_file, item.support_file):
                require(key in files, f'Missing native material {key}.')
            for key in (item.file, item.dark_file, item.flat_file):
                if key not in planes:
                    planes[key] = plane(files[key], key, expected=shape)
            if item.support_file not in covers:
                covers[item.support_file] = plane(files[item.support_file], item.support_file, support=True, expected=shape)
        for path in header.get('witness_files', []):
            key = member_name(path)
            require(key in files, 'A referenced independent witness is missing.')
            witness[key] = plane(files[key], key, expected=shape)
        for node in header.get('centers_xy', []):
            position(node, shape[1], shape[0], 'Reference outline center')
    fingerprint = digest(payload)
    checksums = {key: digest(data) for key, data in files.items()}
    expected = header.get('member_sha256', {})
    require(isinstance(expected, dict) and all(checksums.get(key) == value for key, value in expected.items()),
            'The native material fingerprints do not agree with their capture ledger.')
    return Acquisition('nw-' + fingerprint[:28], fingerprint, label, bool(header.get('synthetic', microscope == 'stage')),
                       microscope, material, shape, pitch, header, files, exposures, planes, covers, witness, checksums)


def fixture_catalog():
    entries = []
    for path in sorted(FIXTURES.glob('*.zip')):
        with ZipFile(path) as source:
            header = json_object(source.read('native.json'), 'Demo acquisition metadata')
        label = path.stem.replace('-', ' ').capitalize()
        entries.append({'fixture': path.stem, 'name': label, 'kind': header.get('kind', 'stage'), 'bytes': path.stat().st_size})
    return entries


def fixture_bytes(key):
    key = reference_key(key, 'Teaching sample')
    path = FIXTURES / (key + '.zip')
    require(path.is_file(), 'This teaching sample was not bundled.', 404)
    return path.read_bytes()
