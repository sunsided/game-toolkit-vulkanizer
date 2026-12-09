//! Size-dependent GPU resources: the depth buffer and the depth pyramid (HZB).

use game_toolkit::prelude::wgpu;

/// Format of the depth buffer. Reversed Z: 1 at the near plane, 0 at infinity.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Format of the depth pyramid. A storage format that every WebGPU adapter supports.
const HZB_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;

/// The depth buffer and the depth pyramid for one target size.
pub struct Targets {
    /// Target size in pixels that these resources were made for.
    pub size: [u32; 2],
    /// View of the depth buffer, for the render passes and the first HZB kernel.
    pub depth: wgpu::TextureView,
    /// View of every mip of the depth pyramid, for the cull pass.
    pub hzb: wgpu::TextureView,
    /// One single-mip view per pyramid level, finest first.
    pub hzb_mips: Vec<wgpu::TextureView>,
    /// Size of pyramid mip 0 in texels: the largest power of two at most the target size,
    /// per axis.
    pub hzb_size: [u32; 2],
}

impl Targets {
    /// Creates the resources for a target of `size` pixels (each axis at least 1).
    pub fn new(device: &wgpu::Device, size: [u32; 2]) -> Self {
        let size = size.map(|s| s.max(1));
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("vulkanizer.depth"),
                size: extent(size),
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default());

        let hzb_size = size.map(previous_power_of_two);
        let mips = mip_count(hzb_size);
        let hzb = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vulkanizer.hzb"),
            size: extent(hzb_size),
            mip_level_count: mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HZB_FORMAT,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hzb_mips = (0..mips)
            .map(|mip| {
                hzb.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("vulkanizer.hzb.mip"),
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    ..wgpu::TextureViewDescriptor::default()
                })
            })
            .collect();

        Self {
            size,
            depth,
            hzb: hzb.create_view(&wgpu::TextureViewDescriptor::default()),
            hzb_mips,
            hzb_size,
        }
    }

    /// Number of levels of the depth pyramid.
    pub fn hzb_mip_count(&self) -> u32 {
        mip_count(self.hzb_size)
    }
}

/// A 2D texture extent.
fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

/// The largest power of two at most `n`. `n` must be at least 1.
fn previous_power_of_two(n: u32) -> u32 {
    1 << n.ilog2()
}

/// Number of mips down to 1 × 1 for a texture of `size`. Each axis must be at least 1.
fn mip_count([width, height]: [u32; 2]) -> u32 {
    width.max(height).ilog2() + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hzb_size_rounds_down_to_powers_of_two() {
        assert_eq!([1280, 720].map(previous_power_of_two), [1024, 512]);
        assert_eq!(previous_power_of_two(1), 1);
        assert_eq!(previous_power_of_two(1024), 1024);
        assert_eq!(mip_count([1024, 512]), 11);
        assert_eq!(mip_count([1, 1]), 1);
    }
}
