#include "LLGI.GraphicsWebGPU.h"

#include "LLGI.BufferWebGPU.h"
#include "LLGI.CommandListWebGPU.h"
#include "LLGI.PipelineStateWebGPU.h"
#include "LLGI.RenderPassPipelineStateWebGPU.h"
#include "LLGI.RenderPassWebGPU.h"
#include "LLGI.ShaderWebGPU.h"
#include "LLGI.TextureWebGPU.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

namespace LLGI
{

namespace
{
struct AsyncWaitState
{
	std::atomic<bool> Completed{false};
	std::atomic<bool> Succeeded{false};
};

uint32_t AlignTo(uint32_t value, uint32_t alignment) { return (value + alignment - 1) / alignment * alignment; }

uint32_t GetFormatBytesPerPixel(TextureFormatType format)
{
	switch (format)
	{
	case TextureFormatType::R8_UNORM:
		return 1;
	case TextureFormatType::R32G32B32A32_FLOAT:
		return 16;
	default:
		return 4;
	}
}

#if defined(__EMSCRIPTEN__)
void WaitForQueue(wgpu::Queue& queue)
{
#if defined(LLGI_WEBGPU_NO_BLOCKING_WAIT)
	return;
#endif
	auto state = std::make_shared<AsyncWaitState>();
	queue.OnSubmittedWorkDone(wgpu::CallbackMode::AllowSpontaneous,
							  [state](wgpu::QueueWorkDoneStatus status, wgpu::StringView)
							  {
								  state->Succeeded.store(status == wgpu::QueueWorkDoneStatus::Success, std::memory_order_relaxed);
								  state->Completed.store(true, std::memory_order_release);
							  });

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

	if (!state->Completed.load(std::memory_order_acquire) || !state->Succeeded.load(std::memory_order_relaxed))
	{
		Log(LogType::Warning, "Timed out or failed while waiting for WebGPU queue completion.");
	}
}
#else
void WaitForQueue(wgpu::Instance& instance, wgpu::Queue& queue)
{
	if (instance == nullptr)
	{
		return;
	}

	bool succeeded = false;
	auto future = queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
											[&succeeded](wgpu::QueueWorkDoneStatus status, wgpu::StringView)
											{ succeeded = status == wgpu::QueueWorkDoneStatus::Success; });
	instance.WaitAny(future, std::numeric_limits<uint64_t>::max());

	if (!succeeded)
	{
		Log(LogType::Warning, "Failed while waiting for WebGPU queue completion.");
	}
}
#endif
} // namespace

// Constant buffers are sub-allocated from large chunks, which are uploaded at once when a command list is executed.
class SingleFrameMemoryPoolWebGPU : public SingleFrameMemoryPool
{
	static constexpr int32_t ChunkSize = 256 * 1024;
	static constexpr int32_t OffsetAlignment = 256; // upper limit of minUniformBufferOffsetAlignment

	struct Chunk
	{
		wgpu::Buffer buffer;
		std::vector<uint8_t> memory;
		int32_t used = 0;
		int32_t flushed = 0;
	};

	wgpu::Device device_;
	std::vector<std::unique_ptr<Chunk>> chunks_;
	size_t currentChunk_ = 0;

	static std::vector<SingleFrameMemoryPoolWebGPU*>& GetPools()
	{
		static std::vector<SingleFrameMemoryPoolWebGPU*> pools;
		return pools;
	}

	void Flush()
	{
		for (auto& chunk : chunks_)
		{
			if (chunk->used > chunk->flushed)
			{
				device_.GetQueue().WriteBuffer(
					chunk->buffer, chunk->flushed, chunk->memory.data() + chunk->flushed, chunk->used - chunk->flushed);
				chunk->flushed = chunk->used;
			}
		}
	}

public:
	SingleFrameMemoryPoolWebGPU(wgpu::Device device, int32_t swapBufferCount) : SingleFrameMemoryPool(swapBufferCount), device_(device)
	{
		GetPools().push_back(this);
	}

	~SingleFrameMemoryPoolWebGPU() override
	{
		auto& pools = GetPools();
		pools.erase(std::remove(pools.begin(), pools.end(), this), pools.end());
	}

	static void FlushAll(const wgpu::Device& device)
	{
		for (auto pool : GetPools())
		{
			if (pool->device_.Get() == device.Get())
			{
				pool->Flush();
			}
		}
	}

	void NewFrame() override
	{
		// Slices written but not executed yet would otherwise be lost.
		Flush();
		SingleFrameMemoryPool::NewFrame();
		for (auto& chunk : chunks_)
		{
			chunk->used = 0;
			chunk->flushed = 0;
		}
		currentChunk_ = 0;
	}

	Buffer* CreateConstantBuffer(int32_t size) override
	{
		if (size <= 0)
		{
			return nullptr;
		}

		const auto allocationSize = static_cast<int32_t>(AlignTo(size, OffsetAlignment));
		while (currentChunk_ < chunks_.size() &&
			   chunks_[currentChunk_]->used + allocationSize > static_cast<int32_t>(chunks_[currentChunk_]->memory.size()))
		{
			currentChunk_++;
		}

		if (currentChunk_ == chunks_.size())
		{
			auto chunk = std::make_unique<Chunk>();
			chunk->memory.resize(std::max(ChunkSize, allocationSize));
			wgpu::BufferDescriptor desc{};
			desc.size = chunk->memory.size();
			desc.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
			chunk->buffer = device_.CreateBuffer(&desc);
			if (chunk->buffer == nullptr)
			{
				return nullptr;
			}
			chunks_.push_back(std::move(chunk));
		}

		auto& chunk = *chunks_[currentChunk_];
		auto obj = new BufferWebGPU();
		obj->InitializeSlice(
			chunk.buffer, chunk.memory.data() + chunk.used, chunk.used, size, static_cast<int32_t>(AlignTo(size, 16)));
		chunk.used += allocationSize;
		return obj;
	}
};

GraphicsWebGPU::GraphicsWebGPU(wgpu::Device device) : device_(device) { queue_ = device.GetQueue(); }

GraphicsWebGPU::GraphicsWebGPU(wgpu::Device device, wgpu::Instance instance) : device_(device), instance_(instance)
{
	queue_ = device.GetQueue();
}

void GraphicsWebGPU::SetWindowSize(const Vec2I& windowSize) {}

void GraphicsWebGPU::Execute(CommandList* commandList)
{
	SingleFrameMemoryPoolWebGPU::FlushAll(device_);

	auto commandListWgpu = static_cast<CommandListWebGPU*>(commandList);
	auto cb = commandListWgpu->GetCommandBuffer();
	queue_.Submit(1, &cb);
	commandListWgpu->TrackSubmission();
}

void GraphicsWebGPU::WaitFinish()
{
#if defined(__EMSCRIPTEN__)
	if (queue_ != nullptr)
	{
		WaitForQueue(queue_);
	}
#else
	if (queue_ != nullptr && instance_ != nullptr)
	{
		WaitForQueue(instance_, queue_);
	}
	else if (device_ != nullptr)
	{
		device_.Tick();
	}
#endif
}

Buffer* GraphicsWebGPU::CreateBuffer(BufferUsageType usage, int32_t size)
{
	auto obj = new BufferWebGPU();
	if (!obj->Initialize(GetDevice(), usage, size, instance_))
	{
		SafeRelease(obj);
		return nullptr;
	}

	return obj;
}

Shader* GraphicsWebGPU::CreateShader(DataStructure* data, int32_t count)
{
	auto obj = new ShaderWebGPU();
	if (!obj->Initialize(GetDevice(), data, count))
	{
		SafeRelease(obj);
		return nullptr;
	}
	return obj;
}

PipelineState* GraphicsWebGPU::CreatePiplineState()
{
	auto pipelineState = new PipelineStateWebGPU(GetDevice());

	// TODO : error check
	return pipelineState;
}

SingleFrameMemoryPool* GraphicsWebGPU::CreateSingleFrameMemoryPool(int32_t constantBufferPoolSize, int32_t drawingCount)
{
	return new SingleFrameMemoryPoolWebGPU(GetDevice(), 1);
}

CommandList* GraphicsWebGPU::CreateCommandList(SingleFrameMemoryPool* memoryPool)
{
	auto commandList = new CommandListWebGPU(GetDevice());

	// TODO : error check
	return commandList;
}

RenderPass* GraphicsWebGPU::CreateRenderPass(Texture** textures, int32_t textureCount, Texture* depthTexture)
{
	assert(textures != nullptr);
	if (textures == nullptr)
		return nullptr;

	for (int32_t i = 0; i < textureCount; i++)
	{
		assert(textures[i] != nullptr);
		if (textures[i] == nullptr)
			return nullptr;
	}

	auto dt = static_cast<TextureWebGPU*>(depthTexture);

	auto renderPass = new RenderPassWebGPU();
	if (!renderPass->Initialize(textures, textureCount, dt, nullptr, nullptr))
	{
		SafeRelease(renderPass);
	}

	return renderPass;
}

RenderPass*
GraphicsWebGPU::CreateRenderPass(Texture* texture, Texture* resolvedTexture, Texture* depthTexture, Texture* resolvedDepthTexture)
{
	if (texture == nullptr)
		return nullptr;

	auto dt = static_cast<const TextureWebGPU*>(depthTexture);
	auto rt = static_cast<const TextureWebGPU*>(resolvedTexture);
	auto rdt = static_cast<const TextureWebGPU*>(resolvedDepthTexture);

	auto renderPass = new RenderPassWebGPU();
	if (!renderPass->Initialize((&texture), 1, (TextureWebGPU*)dt, (TextureWebGPU*)rt, (TextureWebGPU*)rdt))
	{
		SafeRelease(renderPass);
	}

	return renderPass;
}

Texture* GraphicsWebGPU::CreateTexture(uint64_t id) { return nullptr; }

Texture* GraphicsWebGPU::CreateTexture(const TextureParameter& parameter)
{
	auto obj = new TextureWebGPU();
	if (!obj->Initialize(GetDevice(), parameter, instance_))
	{
		SafeRelease(obj);
		return nullptr;
	}
	return obj;
}

Texture* GraphicsWebGPU::CreateTexture(const TextureInitializationParameter& parameter)
{
	TextureParameter param;
	param.Dimension = 2;
	param.Format = parameter.Format;
	param.MipLevelCount = parameter.MipMapCount;
	param.IsMipmapGenerationEnabled = parameter.MipMapCount > 1;
	param.SampleCount = 1;
	param.Size = {parameter.Size.X, parameter.Size.Y, 1};
	return CreateTexture(param);
}

Texture* GraphicsWebGPU::CreateRenderTexture(const RenderTextureInitializationParameter& parameter)
{
	TextureParameter param;
	param.Dimension = 2;
	param.Format = parameter.Format;
	param.MipLevelCount = 1;
	param.SampleCount = parameter.SamplingCount;
	param.Size = {parameter.Size.X, parameter.Size.Y, 1};
	param.Usage = TextureUsageType::RenderTarget;
	return CreateTexture(param);
}

Texture* GraphicsWebGPU::CreateDepthTexture(const DepthTextureInitializationParameter& parameter)
{
	auto format = TextureFormatType::D32;
	if (parameter.Mode == DepthTextureMode::DepthStencil)
	{
		format = TextureFormatType::D24S8;
	}

	TextureParameter param;
	param.Dimension = 2;
	param.Format = format;
	param.MipLevelCount = 1;
	param.SampleCount = parameter.SamplingCount;
	param.Size = {parameter.Size.X, parameter.Size.Y, 1};
	param.Usage = TextureUsageType::RenderTarget;
	return CreateTexture(param);
}

std::vector<uint8_t> GraphicsWebGPU::CaptureRenderTarget(Texture* renderTarget)
{
	auto texture = static_cast<TextureWebGPU*>(renderTarget);
	if (texture == nullptr)
	{
		return std::vector<uint8_t>();
	}

	const auto size = texture->GetSizeAs2D();
	const auto bytesPerPixel = GetFormatBytesPerPixel(texture->GetFormat());
	const auto unalignedBytesPerRow = static_cast<uint32_t>(size.X) * bytesPerPixel;
	const auto bytesPerRow = AlignTo(unalignedBytesPerRow, 256);
	const auto bufferSize = static_cast<uint64_t>(bytesPerRow) * static_cast<uint32_t>(size.Y);

	wgpu::BufferDescriptor bufferDesc{};
	bufferDesc.size = bufferSize;
	bufferDesc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
	auto readbackBuffer = device_.CreateBuffer(&bufferDesc);

	wgpu::CommandEncoderDescriptor encoderDesc{};
	auto encoder = device_.CreateCommandEncoder(&encoderDesc);

	wgpu::TexelCopyTextureInfo src{};
	src.texture = texture->GetTexture();
	src.aspect = wgpu::TextureAspect::All;

	wgpu::TexelCopyBufferInfo dst{};
	dst.buffer = readbackBuffer;
	dst.layout.offset = 0;
	dst.layout.bytesPerRow = bytesPerRow;
	dst.layout.rowsPerImage = static_cast<uint32_t>(size.Y);

	wgpu::Extent3D extent{};
	extent.width = static_cast<uint32_t>(size.X);
	extent.height = static_cast<uint32_t>(size.Y);
	extent.depthOrArrayLayers = 1;
	encoder.CopyTextureToBuffer(&src, &dst, &extent);

	auto commandBuffer = encoder.Finish();
	queue_.Submit(1, &commandBuffer);

	auto state = std::make_shared<AsyncWaitState>();
	auto future = readbackBuffer.MapAsync(wgpu::MapMode::Read,
										  0,
										  bufferSize,
#if defined(__EMSCRIPTEN__)
										  wgpu::CallbackMode::AllowSpontaneous,
#else
										  instance_ != nullptr ? wgpu::CallbackMode::WaitAnyOnly : wgpu::CallbackMode::AllowProcessEvents,
#endif
										  [state](wgpu::MapAsyncStatus status, wgpu::StringView)
										  {
											  state->Succeeded.store(status == wgpu::MapAsyncStatus::Success, std::memory_order_relaxed);
											  state->Completed.store(true, std::memory_order_release);
										  });

	if (instance_ != nullptr)
	{
		instance_.WaitAny(future, 5ULL * 1000ULL * 1000ULL * 1000ULL);
	}
	else
	{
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
	}

	std::vector<uint8_t> ret(static_cast<size_t>(unalignedBytesPerRow) * static_cast<size_t>(size.Y));
	if (!state->Completed.load(std::memory_order_acquire) || !state->Succeeded.load(std::memory_order_relaxed))
	{
		Log(LogType::Warning, "Timed out or failed while waiting for WebGPU readback.");
		return ret;
	}

	auto mapped = static_cast<const uint8_t*>(readbackBuffer.GetConstMappedRange(0, bufferSize));
	for (int32_t y = 0; y < size.Y; y++)
	{
		memcpy(ret.data() + static_cast<size_t>(y) * unalignedBytesPerRow,
			   mapped + static_cast<size_t>(y) * bytesPerRow,
			   unalignedBytesPerRow);
	}
	readbackBuffer.Unmap();
	return ret;
}

void GraphicsWebGPU::CaptureRenderTargetAsync(Texture* renderTarget, std::function<void(std::vector<uint8_t>)> callback)
{
	struct ReadbackState
	{
		wgpu::Buffer Buffer;
		uint32_t UnalignedBytesPerRow = 0;
		uint32_t BytesPerRow = 0;
		int32_t Height = 0;
		uint64_t BufferSize = 0;
		std::function<void(std::vector<uint8_t>)> Callback;
	};

	auto* texture = static_cast<TextureWebGPU*>(renderTarget);
	if (texture == nullptr || !callback)
	{
		if (callback)
		{
			callback({});
		}
		return;
	}

	const auto size = texture->GetSizeAs2D();
	const auto bytesPerPixel = GetFormatBytesPerPixel(texture->GetFormat());
	const auto unalignedBytesPerRow = static_cast<uint32_t>(size.X) * bytesPerPixel;
	const auto bytesPerRow = AlignTo(unalignedBytesPerRow, 256);
	const auto bufferSize = static_cast<uint64_t>(bytesPerRow) * static_cast<uint32_t>(size.Y);

	wgpu::BufferDescriptor bufferDesc{};
	bufferDesc.size = bufferSize;
	bufferDesc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
	auto state = std::make_shared<ReadbackState>();
	state->Buffer = device_.CreateBuffer(&bufferDesc);
	state->UnalignedBytesPerRow = unalignedBytesPerRow;
	state->BytesPerRow = bytesPerRow;
	state->Height = size.Y;
	state->BufferSize = bufferSize;
	state->Callback = std::move(callback);

	auto encoder = device_.CreateCommandEncoder();
	wgpu::TexelCopyTextureInfo src{};
	src.texture = texture->GetTexture();
	src.aspect = wgpu::TextureAspect::All;
	wgpu::TexelCopyBufferInfo dst{};
	dst.buffer = state->Buffer;
	dst.layout.bytesPerRow = bytesPerRow;
	dst.layout.rowsPerImage = static_cast<uint32_t>(size.Y);
	wgpu::Extent3D extent{};
	extent.width = static_cast<uint32_t>(size.X);
	extent.height = static_cast<uint32_t>(size.Y);
	extent.depthOrArrayLayers = 1;
	encoder.CopyTextureToBuffer(&src, &dst, &extent);
	auto commandBuffer = encoder.Finish();
	queue_.Submit(1, &commandBuffer);

	state->Buffer.MapAsync(wgpu::MapMode::Read,
						   0,
						   bufferSize,
						   wgpu::CallbackMode::AllowSpontaneous,
						   [state](wgpu::MapAsyncStatus status, wgpu::StringView message)
						   {
							   std::vector<uint8_t> result;
							   if (status == wgpu::MapAsyncStatus::Success)
							   {
								   result.resize(static_cast<size_t>(state->UnalignedBytesPerRow) * static_cast<size_t>(state->Height));
								   auto mapped = static_cast<const uint8_t*>(state->Buffer.GetConstMappedRange(0, state->BufferSize));
								   if (mapped == nullptr)
								   {
#if defined(__EMSCRIPTEN__)
									   emscripten_log(EM_LOG_ERROR, "LLGI WebGPU async readback returned no mapped range.");
#endif
									   result.clear();
								   }
								   for (int32_t y = 0; mapped != nullptr && y < state->Height; y++)
								   {
									   memcpy(result.data() + static_cast<size_t>(y) * state->UnalignedBytesPerRow,
											  mapped + static_cast<size_t>(y) * state->BytesPerRow,
											  state->UnalignedBytesPerRow);
								   }
								   if (mapped != nullptr)
								   {
									   state->Buffer.Unmap();
								   }
							   }
							   else
							   {
#if defined(__EMSCRIPTEN__)
								   emscripten_log(EM_LOG_ERROR,
												  "LLGI WebGPU async readback MapAsync failed: status=%d message=%.*s",
												  static_cast<int>(status),
												  static_cast<int>(message.length),
												  message.data != nullptr ? message.data : "");
#endif
							   }
							   state->Callback(std::move(result));
						   });
}

RenderPassPipelineState* GraphicsWebGPU::CreateRenderPassPipelineState(RenderPass* renderPass)
{
	return CreateRenderPassPipelineState(renderPass->GetKey());
}

RenderPassPipelineState* GraphicsWebGPU::CreateRenderPassPipelineState(const RenderPassPipelineStateKey& key)
{
	// already?
	{
		auto it = renderPassPipelineStates_.find(key);

		if (it != renderPassPipelineStates_.end())
		{
			auto ret = it->second;

			if (ret != nullptr)
			{
				auto ptr = ret.get();
				SafeAddRef(ptr);
				return ptr;
			}
		}
	}

	std::shared_ptr<RenderPassPipelineStateWebGPU> ret = LLGI::CreateSharedPtr<>(new RenderPassPipelineStateWebGPU());
	ret->SetKey(key);

	renderPassPipelineStates_[key] = ret;

	{
		auto ptr = ret.get();
		SafeAddRef(ptr);
		return ptr;
	}
}

} // namespace LLGI
