//! Image pages and encoded image fetches for datasets and benchmarks.

use crate::api::*;

use super::HttpBackend;
use super::transport::seg;

pub(super) const IMAGE_LIMIT: u64 = 64 << 20;

impl HttpBackend {
    pub(super) fn images_for(&self, id: &str, q: &ImageQuery) -> ApiResult<ImagePage> {
        let base = format!("/datasets/{}/images", seg(id));
        let (total, images) = self.paged(
            q.offset,
            q.limit,
            |offset, limit| {
                let mut path = format!("{base}?offset={offset}&limit={limit}");
                if let Some(s) = q.split {
                    path.push_str(&format!("&split={}", s.as_str()));
                }
                if let Some(c) = q.class {
                    path.push_str(&format!("&class={c}"));
                }
                path
            },
            |p: ImagePage| (p.total, p.images),
        )?;
        Ok(ImagePage { total, images })
    }

    pub(super) fn image_for(
        &self,
        dataset_id: &str,
        image_id: &str,
        thumb: Option<u32>,
    ) -> ApiResult<ImageData> {
        let q = thumb.map_or(String::new(), |t| format!("?thumb={t}"));
        let path = format!("/datasets/{}/images/{}{q}", seg(dataset_id), seg(image_id));
        Ok(ImageData::Encoded(self.get_bytes(&path, IMAGE_LIMIT)?))
    }

    pub(super) fn bench_image_for(
        &self,
        id: &str,
        image_id: &str,
        condition: Option<(&str, u8)>,
        thumb: Option<u32>,
    ) -> ApiResult<ImageData> {
        let mut path = format!("/bench/benchmarks/{}/images/{}", seg(id), seg(image_id));
        let mut q = Vec::new();
        if let Some((c, s)) = condition {
            q.push(format!("condition={}", seg(c)));
            q.push(format!("severity={s}"));
        }
        if let Some(t) = thumb {
            q.push(format!("thumb={t}"));
        }
        if !q.is_empty() {
            path.push('?');
            path.push_str(&q.join("&"));
        }
        Ok(ImageData::Encoded(self.get_bytes(&path, IMAGE_LIMIT)?))
    }
}
