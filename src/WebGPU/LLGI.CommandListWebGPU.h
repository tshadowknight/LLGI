#pragma once

#include "../LLGI.CommandList.h"
#include "LLGI.BaseWebGPU.h"
#include <array>
#include <atomic>
#include <unordered_map>
#include <vector>

namespace LLGI
{

class PipelineStateWebGPU;

class CommandListWebGPU : public CommandList
{
	struct CachedBindGroup
	{
		wgpu::BindGroupLayout layout;
		// Holds references, so the handles used for comparison cannot be recycled while cached.
		std::vector<wgpu::BindGroupEntry> entries;
		wgpu::BindGroup bindGroup;
		uint64_t lastUsedFrame = 0;
	};

	struct BoundBindGroup
	{
		WGPUBindGroup bindGroup = nullptr;
		std::vector<uint32_t> dynamicOffsets;
	};

	std::shared_ptr<std::atomic<int>> completion_;
	wgpu::Device device_;
	wgpu::CommandBuffer commandBuffer_;
	wgpu::CommandEncoder commandEncorder_;
	wgpu::RenderPassEncoder renderPassEncorder_;
	wgpu::ComputePassEncoder computePassEncorder_;
	wgpu::Sampler samplers_[3][2];
	wgpu::Texture fallbackTexture_;
	wgpu::TextureView fallbackTextureView_;
	std::unordered_multimap<size_t, CachedBindGroup> bindGroupCache_;
	uint64_t frame_ = 0;
	std::array<BoundBindGroup, 3> boundRenderBindGroups_;
	std::array<BoundBindGroup, 3> boundComputeBindGroups_;
	PipelineState* boundRenderPipeline_ = nullptr;

	// reused to avoid allocations for each draw
	std::array<std::vector<wgpu::BindGroupEntry>, 3> bindGroupEntries_;
	std::vector<uint32_t> dynamicOffsets_;

	void ResetBoundRenderState();
	void ResetBoundComputeState();
	void RemoveUnusedBindGroups();
	const wgpu::BindGroup& GetOrCreateBindGroup(const wgpu::BindGroupLayout& layout, const std::vector<wgpu::BindGroupEntry>& entries);
	void CollectConstantBufferEntries(PipelineStateWebGPU* pipeline);
	// Returns false when the bind group is already bound with the same offsets.
	static bool UpdateBound(BoundBindGroup& bound, const wgpu::BindGroup& bindGroup, const std::vector<uint32_t>& dynamicOffsets);
	void SetBindGroups(PipelineStateWebGPU* pipeline, bool isCompute);
	bool PrepareStandaloneCommand(const char* commandName);

public:
	CommandListWebGPU(wgpu::Device device);

	void Begin() override;

	bool BeginWithPlatform(void* platformContextPtr) override;

	void End() override;

	void EndWithPlatform() override;

	bool SetViewport(float x, float y, float width, float height, float minDepth = 0.0f, float maxDepth = 1.0f) override;
	void BeginRenderPass(RenderPass* renderPass) override;

	void EndRenderPass() override;

	bool BeginRenderPassWithPlatformPtr(void* platformPtr) override;

	bool EndRenderPassWithPlatformPtr() override;

	void Draw(int32_t primitiveCount, int32_t instanceCount) override;

	void BeginComputePass() override;

	void EndComputePass() override;

	void Dispatch(int32_t groupX, int32_t groupY, int32_t groupZ, int32_t threadX, int32_t threadY, int32_t threadZ) override;

	void SetScissor(int32_t x, int32_t y, int32_t width, int32_t height) override;

	void CopyTexture(Texture* src, Texture* dst) override;

	void CopyTexture(
		Texture* src, Texture* dst, const Vec3I& srcPos, const Vec3I& dstPos, const Vec3I& size, int srcLayer, int dstLayer) override;

	void GenerateMipMap(Texture* src) override;

	void CopyBuffer(Buffer* src, Buffer* dst) override;

	void WaitUntilCompleted() override;
	bool TryGetCompleted(bool& completed) const override;
	void TrackSubmission();

	const wgpu::CommandBuffer& GetCommandBuffer() const { return commandBuffer_; }
};

} // namespace LLGI
