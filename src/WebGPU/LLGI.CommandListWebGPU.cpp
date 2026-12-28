#include "LLGI.CommandListWebGPU.h"
#include "LLGI.BufferWebGPU.h"
#include "LLGI.PipelineStateWebGPU.h"
#include "LLGI.RenderPassWebGPU.h"
#include "LLGI.TextureWebGPU.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

namespace LLGI
{
namespace
{
constexpr uint32_t TextureBytesPerRowAlignment = 256;
constexpr std::array<wgpu::FilterMode, 2> TextureFilterModes = {
	wgpu::FilterMode::Nearest,
	wgpu::FilterMode::Linear,
};
constexpr std::array<wgpu::AddressMode, 3> TextureAddressModes = {
	wgpu::AddressMode::ClampToEdge,
	wgpu::AddressMode::Repeat,
	wgpu::AddressMode::MirrorRepeat,
};

ShaderResourceType GetTextureBindingResourceType(TextureWebGPU* texture)
{
	if (texture != nullptr && BitwiseContains(texture->GetParameter().Usage, TextureUsageType::Storage))
	{
		return ShaderResourceType::StorageTexture;
	}
	return ShaderResourceType::Texture;
}

bool NeedsTextureSampler(TextureWebGPU* texture)
{
	return texture == nullptr || !BitwiseContains(texture->GetParameter().Usage, TextureUsageType::Storage);
}
} // namespace

void CommandListWebGPU::ResetBoundRenderState()
{
	for (auto& bound : boundRenderBindGroups_)
	{
		bound.bindGroup = nullptr;
	}
	boundRenderPipeline_ = nullptr;
}

void CommandListWebGPU::ResetBoundComputeState()
{
	for (auto& bound : boundComputeBindGroups_)
	{
		bound.bindGroup = nullptr;
	}
}

void CommandListWebGPU::RemoveUnusedBindGroups()
{
	constexpr uint64_t Interval = 64;
	constexpr uint64_t MaxUnusedFrames = 120;

	frame_++;
	if (frame_ % Interval != 0)
	{
		return;
	}

	for (auto it = bindGroupCache_.begin(); it != bindGroupCache_.end();)
	{
		it = frame_ - it->second.lastUsedFrame > MaxUnusedFrames ? bindGroupCache_.erase(it) : std::next(it);
	}
}

const wgpu::BindGroup& CommandListWebGPU::GetOrCreateBindGroup(const wgpu::BindGroupLayout& layout,
															   const std::vector<wgpu::BindGroupEntry>& entries)
{
	size_t hash = 0;
	const auto combine = [&hash](size_t value) { hash ^= value + 0x9e3779b9 + (hash << 6) + (hash >> 2); };
	combine(reinterpret_cast<size_t>(layout.Get()));
	for (const auto& e : entries)
	{
		combine(e.binding);
		combine(reinterpret_cast<size_t>(e.buffer.Get()));
		combine(static_cast<size_t>(e.offset));
		combine(static_cast<size_t>(e.size));
		combine(reinterpret_cast<size_t>(e.textureView.Get()));
		combine(reinterpret_cast<size_t>(e.sampler.Get()));
	}

	const auto range = bindGroupCache_.equal_range(hash);
	for (auto it = range.first; it != range.second; ++it)
	{
		auto& cached = it->second;
		if (cached.layout.Get() == layout.Get() &&
			std::equal(cached.entries.begin(),
					   cached.entries.end(),
					   entries.begin(),
					   entries.end(),
					   [](const wgpu::BindGroupEntry& lhs, const wgpu::BindGroupEntry& rhs)
					   {
						   return lhs.binding == rhs.binding && lhs.buffer.Get() == rhs.buffer.Get() && lhs.offset == rhs.offset &&
								  lhs.size == rhs.size && lhs.textureView.Get() == rhs.textureView.Get() &&
								  lhs.sampler.Get() == rhs.sampler.Get();
					   }))
		{
			cached.lastUsedFrame = frame_;
			return cached.bindGroup;
		}
	}

	wgpu::BindGroupDescriptor desc{};
	desc.layout = layout;
	desc.entries = entries.data();
	desc.entryCount = entries.size();

	CachedBindGroup created;
	created.layout = layout;
	created.entries = entries;
	created.bindGroup = device_.CreateBindGroup(&desc);
	created.lastUsedFrame = frame_;
	return bindGroupCache_.emplace(hash, std::move(created))->second.bindGroup;
}

void CommandListWebGPU::CollectConstantBufferEntries(PipelineStateWebGPU* pipeline)
{
	for (auto& entries : bindGroupEntries_)
	{
		entries.clear();
	}
	dynamicOffsets_.clear();

	for (size_t unit_ind = 0; unit_ind < constantBuffers_.size(); unit_ind++)
	{
		auto cb = static_cast<BufferWebGPU*>(constantBuffers_[unit_ind]);
		if (cb == nullptr || !pipeline->HasBinding(0, static_cast<uint32_t>(unit_ind), ShaderResourceType::UniformBuffer))
		{
			continue;
		}

		wgpu::BindGroupEntry entry = {};
		entry.binding = static_cast<uint32_t>(unit_ind);
		entry.buffer = cb->GetBuffer();
		entry.size = cb->GetAllocatedSize() - cb->GetOffset();
		if (pipeline->UsesDynamicUniformOffsets())
		{
			dynamicOffsets_.push_back(static_cast<uint32_t>(cb->GetOffset()));
		}
		else
		{
			entry.offset = cb->GetOffset();
		}
		bindGroupEntries_[0].push_back(entry);
	}
}

bool CommandListWebGPU::UpdateBound(BoundBindGroup& bound, const wgpu::BindGroup& bindGroup, const std::vector<uint32_t>& dynamicOffsets)
{
	if (bound.bindGroup == bindGroup.Get() && bound.dynamicOffsets == dynamicOffsets)
	{
		return false;
	}
	bound.bindGroup = bindGroup.Get();
	bound.dynamicOffsets = dynamicOffsets;
	return true;
}

void CommandListWebGPU::SetBindGroups(PipelineStateWebGPU* pipeline, bool isCompute)
{
	static const std::vector<uint32_t> noOffsets;

	for (uint32_t i = 0; i < static_cast<uint32_t>(bindGroupEntries_.size()); i++)
	{
		if (bindGroupEntries_[i].empty())
		{
			continue;
		}

		const auto& bindGroup = GetOrCreateBindGroup(pipeline->GetBindGroupLayout(i), bindGroupEntries_[i]);
		const auto& offsets = i == 0 ? dynamicOffsets_ : noOffsets;
		if (isCompute)
		{
			if (UpdateBound(boundComputeBindGroups_[i], bindGroup, offsets))
			{
				computePassEncorder_.SetBindGroup(i, bindGroup, offsets.size(), offsets.data());
			}
		}
		else if (UpdateBound(boundRenderBindGroups_[i], bindGroup, offsets))
		{
			renderPassEncorder_.SetBindGroup(i, bindGroup, offsets.size(), offsets.data());
		}
	}
}

bool CommandListWebGPU::PrepareStandaloneCommand(const char* commandName)
{
	if (isInRenderPass_ && !doesBeginWithPlatform_)
	{
		Log(LogType::Error, std::string("Please call ") + commandName + " outside of RenderPass");
		return false;
	}

	EndComputePass();
	return true;
}

CommandListWebGPU::CommandListWebGPU(wgpu::Device device) : device_(device)
{
	wgpu::TextureDescriptor fallbackTextureDesc{};
	fallbackTextureDesc.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
	fallbackTextureDesc.dimension = wgpu::TextureDimension::e2D;
	fallbackTextureDesc.format = wgpu::TextureFormat::RGBA8Unorm;
	fallbackTextureDesc.mipLevelCount = 1;
	fallbackTextureDesc.sampleCount = 1;
	fallbackTextureDesc.size.width = 1;
	fallbackTextureDesc.size.height = 1;
	fallbackTextureDesc.size.depthOrArrayLayers = 1;
	fallbackTexture_ = device_.CreateTexture(&fallbackTextureDesc);
	fallbackTextureView_ = fallbackTexture_.CreateView();

	std::array<uint8_t, TextureBytesPerRowAlignment> fallbackTextureData{};
	fallbackTextureData[0] = 255;
	fallbackTextureData[1] = 255;
	fallbackTextureData[2] = 255;
	fallbackTextureData[3] = 255;
	wgpu::TexelCopyTextureInfo fallbackDst{};
	fallbackDst.texture = fallbackTexture_;
	fallbackDst.aspect = wgpu::TextureAspect::All;
	wgpu::TexelCopyBufferLayout fallbackLayout{};
	fallbackLayout.bytesPerRow = TextureBytesPerRowAlignment;
	fallbackLayout.rowsPerImage = 1;
	wgpu::Extent3D fallbackExtent{};
	fallbackExtent.width = 1;
	fallbackExtent.height = 1;
	fallbackExtent.depthOrArrayLayers = 1;
	device_.GetQueue().WriteTexture(&fallbackDst, fallbackTextureData.data(), fallbackTextureData.size(), &fallbackLayout, &fallbackExtent);

	for (int w = 0; w < 3; w++)
	{
		for (int f = 0; f < 2; f++)
		{
			wgpu::SamplerDescriptor samplerDesc{};

			samplerDesc.magFilter = TextureFilterModes[f];
			samplerDesc.minFilter = TextureFilterModes[f];
			// LLGI exposes min/mag filtering only, so keep mip selection point-filtered.
			samplerDesc.mipmapFilter = wgpu::MipmapFilterMode::Nearest;
			samplerDesc.lodMinClamp = 0.0f;
			samplerDesc.lodMaxClamp = 32.0f;
			samplerDesc.maxAnisotropy = 1;
			samplerDesc.addressModeU = TextureAddressModes[w];
			samplerDesc.addressModeV = TextureAddressModes[w];
			samplerDesc.addressModeW = TextureAddressModes[w];
			samplers_[w][f] = device.CreateSampler(&samplerDesc);
		}
	}
}

void CommandListWebGPU::Begin()
{
	RemoveUnusedBindGroups();
	wgpu::CommandEncoderDescriptor desc = {};
	commandEncorder_ = device_.CreateCommandEncoder(&desc);
	ResetBoundRenderState();
	ResetBoundComputeState();

	CommandList::Begin();
}

bool CommandListWebGPU::BeginWithPlatform(void* platformContextPtr)
{
	if (platformContextPtr == nullptr)
	{
		Begin();
		return true;
	}

	RemoveUnusedBindGroups();
	commandBuffer_ = nullptr;
	commandEncorder_ = wgpu::CommandEncoder::Acquire(reinterpret_cast<WGPUCommandEncoder>(platformContextPtr));
	ResetBoundRenderState();
	ResetBoundComputeState();

	return CommandList::BeginWithPlatform(platformContextPtr);
}

void CommandListWebGPU::End()
{
	commandBuffer_ = commandEncorder_.Finish();
	commandEncorder_ = nullptr;

	CommandList::End();
}

void CommandListWebGPU::EndWithPlatform()
{
	commandEncorder_ = nullptr;
	commandBuffer_ = nullptr;

	CommandList::EndWithPlatform();
}

bool CommandListWebGPU::SetViewport(float x, float y, float width, float height, float minDepth, float maxDepth)
{
	if (!ValidateViewport(x, y, width, height, minDepth, maxDepth)) return false;
	if (renderPassEncorder_ == nullptr) return false;
	renderPassEncorder_.SetViewport(x, y, width, height, minDepth, maxDepth);
	return true;
}

void CommandListWebGPU::BeginRenderPass(RenderPass* renderPass)
{
	EndComputePass();

	auto rp = static_cast<RenderPassWebGPU*>(renderPass);
	rp->RefreshDescriptor();
	const auto& desc = rp->GetDescriptor();

	renderPassEncorder_ = commandEncorder_.BeginRenderPass(&desc);
	ResetBoundRenderState();
	renderPassEncorder_.SetViewport(
		0.0f, 0.0f, static_cast<float>(rp->GetScreenSize().X), static_cast<float>(rp->GetScreenSize().Y), 0.0f, 1.0f);

	CommandList::BeginRenderPass(renderPass);
}

void CommandListWebGPU::EndRenderPass()
{
	if (renderPassEncorder_ != nullptr)
	{
		renderPassEncorder_.End();
		renderPassEncorder_ = nullptr;
	}
	CommandList::EndRenderPass();
}

bool CommandListWebGPU::BeginRenderPassWithPlatformPtr(void* platformPtr)
{
	if (platformPtr == nullptr)
	{
		return false;
	}

	EndComputePass();
	renderPassEncorder_ = wgpu::RenderPassEncoder::Acquire(reinterpret_cast<WGPURenderPassEncoder>(platformPtr));
	ResetBoundRenderState();

	return CommandList::BeginRenderPassWithPlatformPtr(platformPtr);
}

bool CommandListWebGPU::EndRenderPassWithPlatformPtr()
{
	if (renderPassEncorder_ != nullptr)
	{
		renderPassEncorder_ = nullptr;
	}

	CommandList::EndRenderPass();
	return true;
}

void CommandListWebGPU::BeginComputePass()
{
	if (computePassEncorder_ != nullptr)
	{
		return;
	}

	wgpu::ComputePassDescriptor desc{};
	computePassEncorder_ = commandEncorder_.BeginComputePass(&desc);
	ResetBoundComputeState();
}

void CommandListWebGPU::EndComputePass()
{
	if (computePassEncorder_ != nullptr)
	{
		computePassEncorder_.End();
		computePassEncorder_ = nullptr;
	}
}

void CommandListWebGPU::Draw(int32_t primitiveCount, int32_t instanceCount)
{
	BindingVertexBuffer bvb;
	BindingIndexBuffer bib;
	PipelineState* bpip = nullptr;

	bool isVBDirtied = false;
	bool isIBDirtied = false;
	bool isPipDirtied = false;

	GetCurrentVertexBuffer(bvb, isVBDirtied);
	GetCurrentIndexBuffer(bib, isIBDirtied);
	GetCurrentPipelineState(bpip, isPipDirtied);

	assert(bvb.vertexBuffer != nullptr);
	assert(bib.indexBuffer != nullptr);
	assert(bpip != nullptr);

	auto vb = static_cast<BufferWebGPU*>(bvb.vertexBuffer);
	auto ib = static_cast<BufferWebGPU*>(bib.indexBuffer);
	auto pip = static_cast<PipelineStateWebGPU*>(bpip);

	if (vb != nullptr && isVBDirtied)
	{
		renderPassEncorder_.SetVertexBuffer(0, vb->GetBuffer(), bvb.offset, bvb.vertexBuffer->GetSize() - bvb.offset);
	}

	if (ib != nullptr && isIBDirtied)
	{
		const auto format = bib.stride == 2 ? wgpu::IndexFormat::Uint16 : wgpu::IndexFormat::Uint32;
		renderPassEncorder_.SetIndexBuffer(ib->GetBuffer(), format, bib.offset, ib->GetSize() - bib.offset);
	}

	if (pip != nullptr && isPipDirtied && pip != boundRenderPipeline_)
	{
		boundRenderPipeline_ = pip;
		renderPassEncorder_.SetPipeline(pip->GetRenderPipeline());
		renderPassEncorder_.SetStencilReference(pip->StencilRef);
	}

	CollectConstantBufferEntries(pip);
	auto& textureGroupEntries = bindGroupEntries_[1];
	auto& samplerGroupEntries = bindGroupEntries_[2];

	for (int unit_ind = 0; unit_ind < static_cast<int32_t>(currentTextures_.size()); unit_ind++)
	{
		auto texture = static_cast<TextureWebGPU*>(currentTextures_[unit_ind].texture);
		const auto resourceType = GetTextureBindingResourceType(texture);
		if (!pip->HasBinding(1, static_cast<uint32_t>(unit_ind), resourceType))
			continue;
		auto wm = (int32_t)currentTextures_[unit_ind].wrapMode;
		auto mm = (int32_t)currentTextures_[unit_ind].minMagFilter;

		wgpu::BindGroupEntry textureEntry = {};
		textureEntry.binding = unit_ind;
		textureEntry.textureView = texture != nullptr ? texture->GetTextureView() : fallbackTextureView_;
		textureGroupEntries.push_back(textureEntry);

		wgpu::BindGroupEntry samplerEntry = {};
		if (NeedsTextureSampler(texture))
		{
			if (!pip->HasBinding(2, static_cast<uint32_t>(unit_ind), ShaderResourceType::Sampler))
			{
				continue;
			}
			samplerEntry.binding = unit_ind;
			samplerEntry.sampler = samplers_[wm][mm];
			samplerGroupEntries.push_back(samplerEntry);
		}
	}

	for (int unit_ind = 0; unit_ind < static_cast<int32_t>(storageBuffers_.size()); unit_ind++)
	{
		if (storageBuffers_[unit_ind].storageBuffer == nullptr)
		{
			continue;
		}
		if (!pip->HasBinding(
				1, static_cast<uint32_t>(unit_ind), ShaderResourceType::StorageBuffer, storageBuffers_[unit_ind].binding.Access))
		{
			continue;
		}

		auto buffer = static_cast<BufferWebGPU*>(storageBuffers_[unit_ind].storageBuffer);
		wgpu::BindGroupEntry bufferEntry = {};
		bufferEntry.binding = static_cast<uint32_t>(unit_ind);
		bufferEntry.buffer = buffer->GetBuffer();
		bufferEntry.offset = buffer->GetOffset();
		bufferEntry.size = buffer->GetSize();
		textureGroupEntries.push_back(bufferEntry);
	}

	SetBindGroups(pip, false);

	int indexPerPrim = 0;

	if (pip->Topology == TopologyType::Triangle)
	{
		indexPerPrim = 3;
	}
	else if (pip->Topology == TopologyType::Line)
	{
		indexPerPrim = 2;
	}
	else if (pip->Topology == TopologyType::Point)
	{
		indexPerPrim = 1;
	}
	else
	{
		assert(0);
	}

	renderPassEncorder_.DrawIndexed(primitiveCount * indexPerPrim, instanceCount, 0, 0, 0);
	CommandList::Draw(primitiveCount, instanceCount);
}

void CommandListWebGPU::Dispatch(int32_t groupX, int32_t groupY, int32_t groupZ, int32_t threadX, int32_t threadY, int32_t threadZ)
{
	PipelineState* bpip = nullptr;
	bool isPipDirtied = false;
	GetCurrentPipelineState(bpip, isPipDirtied);
	auto pip = static_cast<PipelineStateWebGPU*>(bpip);
	if (pip == nullptr)
	{
		return;
	}

	bool isComputePassStarted = false;
	if (computePassEncorder_ == nullptr)
	{
		BeginComputePass();
		isComputePassStarted = true;
	}

	if (isComputePassStarted || isPipDirtied)
	{
		computePassEncorder_.SetPipeline(pip->GetComputePipeline());
	}

	CollectConstantBufferEntries(pip);
	auto& textureGroupEntries = bindGroupEntries_[1];
	auto& samplerAndBufferGroupEntries = bindGroupEntries_[2];

	for (int unit_ind = 0; unit_ind < static_cast<int32_t>(currentTextures_.size()); unit_ind++)
	{
		auto texture = static_cast<TextureWebGPU*>(currentTextures_[unit_ind].texture);
		const auto resourceType = GetTextureBindingResourceType(texture);
		if (!pip->HasBinding(1, static_cast<uint32_t>(unit_ind), resourceType))
		{
			continue;
		}

		auto wm = (int32_t)currentTextures_[unit_ind].wrapMode;
		auto mm = (int32_t)currentTextures_[unit_ind].minMagFilter;

		wgpu::BindGroupEntry textureEntry{};
		textureEntry.binding = unit_ind;
		textureEntry.textureView = texture != nullptr ? texture->GetTextureView() : fallbackTextureView_;
		textureGroupEntries.push_back(textureEntry);

		if (NeedsTextureSampler(texture))
		{
			if (!pip->HasBinding(2, static_cast<uint32_t>(unit_ind), ShaderResourceType::Sampler))
			{
				continue;
			}
			wgpu::BindGroupEntry samplerEntry{};
			samplerEntry.binding = unit_ind;
			samplerEntry.sampler = samplers_[wm][mm];
			samplerAndBufferGroupEntries.push_back(samplerEntry);
		}
	}

	for (int unit_ind = 0; unit_ind < static_cast<int32_t>(storageBuffers_.size()); unit_ind++)
	{
		if (storageBuffers_[unit_ind].storageBuffer == nullptr)
		{
			continue;
		}
		if (!pip->HasBinding(
				2, static_cast<uint32_t>(unit_ind), ShaderResourceType::StorageBuffer, storageBuffers_[unit_ind].binding.Access))
		{
			continue;
		}

		auto buffer = static_cast<BufferWebGPU*>(storageBuffers_[unit_ind].storageBuffer);
		wgpu::BindGroupEntry entry{};
		entry.binding = static_cast<uint32_t>(unit_ind);
		entry.buffer = buffer->GetBuffer();
		entry.offset = buffer->GetOffset();
		entry.size = buffer->GetSize();
		samplerAndBufferGroupEntries.push_back(entry);
	}

	SetBindGroups(pip, true);

	computePassEncorder_.DispatchWorkgroups(groupX, groupY, groupZ);
	CommandList::Dispatch(groupX, groupY, groupZ, threadX, threadY, threadZ);
}

void CommandListWebGPU::SetScissor(int32_t x, int32_t y, int32_t width, int32_t height)
{
	renderPassEncorder_.SetScissorRect(x, y, width, height);
}

void CommandListWebGPU::CopyTexture(Texture* src, Texture* dst)
{
	auto srcTex = static_cast<TextureWebGPU*>(src);
	CopyTexture(src, dst, {0, 0, 0}, {0, 0, 0}, srcTex->GetParameter().Size, 0, 0);
}

void CommandListWebGPU::CopyTexture(
	Texture* src, Texture* dst, const Vec3I& srcPos, const Vec3I& dstPos, const Vec3I& size, int srcLayer, int dstLayer)
{
	if (!PrepareStandaloneCommand("CopyTexture"))
		return;

	auto srcTex = static_cast<TextureWebGPU*>(src);
	auto dstTex = static_cast<TextureWebGPU*>(dst);

	wgpu::TexelCopyTextureInfo srcTexCopy{};
	wgpu::TexelCopyTextureInfo dstTexCopy{};
	wgpu::Extent3D extend3d{};

	srcTexCopy.texture = srcTex->GetTexture();
	srcTexCopy.origin = {static_cast<uint32_t>(srcPos.X), static_cast<uint32_t>(srcPos.Y), static_cast<uint32_t>(srcLayer + srcPos.Z)};
	srcTexCopy.aspect = wgpu::TextureAspect::All;

	dstTexCopy.texture = dstTex->GetTexture();
	dstTexCopy.origin = {static_cast<uint32_t>(dstPos.X), static_cast<uint32_t>(dstPos.Y), static_cast<uint32_t>(dstLayer + dstPos.Z)};
	dstTexCopy.aspect = wgpu::TextureAspect::All;

	extend3d.width = size.X;
	extend3d.height = size.Y;
	extend3d.depthOrArrayLayers = size.Z;

	commandEncorder_.CopyTextureToTexture(&srcTexCopy, &dstTexCopy, &extend3d);
}

void CommandListWebGPU::GenerateMipMap(Texture* src)
{
	if (!PrepareStandaloneCommand("GenerateMipMap"))
		return;

	auto srcTex = static_cast<TextureWebGPU*>(src);
	if (srcTex == nullptr)
	{
		return;
	}

	srcTex->GenerateMipMaps(commandEncorder_);
}

void CommandListWebGPU::CopyBuffer(Buffer* src, Buffer* dst)
{
	if (!PrepareStandaloneCommand("CopyBuffer"))
		return;

	auto srcBuffer = static_cast<BufferWebGPU*>(src);
	auto dstBuffer = static_cast<BufferWebGPU*>(dst);
	if (srcBuffer == nullptr || dstBuffer == nullptr)
	{
		return;
	}

	commandEncorder_.CopyBufferToBuffer(
		srcBuffer->GetBuffer(), 0, dstBuffer->GetBuffer(), 0, std::min(srcBuffer->GetSize(), dstBuffer->GetSize()));

	RegisterReferencedObject(src);
	RegisterReferencedObject(dst);
}

void CommandListWebGPU::WaitUntilCompleted()
{
#if defined(LLGI_WEBGPU_NO_BLOCKING_WAIT)
	return;
#endif
	if (device_ == nullptr)
	{
		return;
	}

	struct WaitState
	{
		std::atomic<bool> Completed{false};
		std::atomic<bool> Succeeded{false};
	};

	auto state = std::make_shared<WaitState>();
	auto queue = device_.GetQueue();
	queue.OnSubmittedWorkDone(
		// This command list owns a device, not an instance. Device::Tick does
		// not dispatch AllowProcessEvents callbacks; allow completion directly.
		wgpu::CallbackMode::AllowSpontaneous,
		[state](wgpu::QueueWorkDoneStatus status, wgpu::StringView)
		{
			state->Succeeded.store(status == wgpu::QueueWorkDoneStatus::Success, std::memory_order_relaxed);
			state->Completed.store(true, std::memory_order_release);
		});

#if defined(__EMSCRIPTEN__)
	const double waitStart = emscripten_get_now();
	while (!state->Completed.load(std::memory_order_acquire))
	{
		if (!YieldToBrowser())
		{
			break;
		}
		if (emscripten_get_now() - waitStart > 5000.0)
		{
			break;
		}
	}
#else
	const auto waitStart = std::chrono::steady_clock::now();
	while (!state->Completed.load(std::memory_order_acquire))
	{
		device_.Tick();
		if (std::chrono::steady_clock::now() - waitStart > std::chrono::seconds(5))
		{
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
#endif

	if (!state->Completed.load(std::memory_order_acquire) || !state->Succeeded.load(std::memory_order_relaxed))
	{
		Log(LogType::Warning, "Timed out or failed while waiting for WebGPU command completion.");
	}
}

void CommandListWebGPU::TrackSubmission()
{
	auto state = std::make_shared<std::atomic<int>>(0);
	completion_ = state;
	device_.GetQueue().OnSubmittedWorkDone(wgpu::CallbackMode::AllowSpontaneous,
		[state](wgpu::QueueWorkDoneStatus status, wgpu::StringView)
		{
			state->store(status == wgpu::QueueWorkDoneStatus::Success ? 1 : -1, std::memory_order_release);
		});
}

bool CommandListWebGPU::TryGetCompleted(bool& completed) const
{
	const auto value = completion_ ? completion_->load(std::memory_order_acquire) : 1;
	completed = value == 1;
	return value >= 0;
}

} // namespace LLGI
