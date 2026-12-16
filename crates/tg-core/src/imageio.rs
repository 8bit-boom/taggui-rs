//! Image decoding that trusts the file's content, not its extension.
//!
//! `image::open` picks the decoder from the extension, so a JPEG/WebP
//! saved as `name - Copy.png` fails with "Invalid PNG signature" (and
//! shows a blank thumbnail). Sniffing the magic bytes handles those files
//! the way Pillow (used by the Python app) does.

use std::path::Path;

use image::{DynamicImage, ImageReader, ImageResult};

/// Open and decode an image, detecting the real format from its header
/// (falling back to the extension when the header is not recognised).
pub fn open_image(path: &Path) -> ImageResult<DynamicImage> {
    ImageReader::open(path)?.with_guessed_format()?.decode()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_a_jpeg_saved_with_a_png_extension() {
        let dir = tempfile::tempdir().unwrap();
        let jpeg = dir.path().join("photo.jpg");
        image::RgbImage::from_pixel(4, 3, image::Rgb([200, 10, 10]))
            .save(&jpeg)
            .unwrap();
        let mislabeled = dir.path().join("photo - Copy.png");
        std::fs::copy(&jpeg, &mislabeled).unwrap();
        // The extension-trusting loader rejects it ...
        assert!(image::open(&mislabeled).is_err());
        // ... the content-sniffing one does not.
        let decoded = open_image(&mislabeled).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (4, 3));
    }

    #[test]
    fn real_png_and_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let png = dir.path().join("a.png");
        image::RgbImage::new(2, 2).save(&png).unwrap();
        assert!(open_image(&png).is_ok());
        assert!(open_image(&dir.path().join("nope.png")).is_err());
    }
}
