
#pragma once

#include <webgpu/webgpu.h>
#include <webgpu/webgpu_cpp.h>
#include "../LLGI.Base.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

namespace LLGI
{

#if defined(__EMSCRIPTEN__)
// Returns false when the build has no Asyncify, blocking is impossible then and the caller has to stop waiting.
inline bool YieldToBrowser()
{
#if defined(LLGI_WEBGPU_NO_BLOCKING_WAIT)
	return false;
#else
	emscripten_sleep(1);
	return true;
#endif
}
#endif

wgpu::BlendOperation Convert(BlendEquationType type);

wgpu::BlendFactor Convert(BlendFuncType type);

wgpu::PrimitiveTopology Convert(TopologyType type);

wgpu::CompareFunction Convert(CompareFuncType type);

wgpu::CompareFunction Convert(DepthFuncType type);

wgpu::CullMode Convert(CullingMode mode);

wgpu::VertexFormat Convert(VertexLayoutFormat format);

wgpu::StencilOperation Convert(StencilOperatorType type);

wgpu::TextureFormat ConvertFormat(TextureFormatType format);

TextureFormatType ConvertFormat(wgpu::TextureFormat format);

int32_t GetSize(VertexLayoutFormat format);

} // namespace std
