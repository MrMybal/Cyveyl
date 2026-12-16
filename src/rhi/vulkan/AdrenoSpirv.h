#pragma once

// Workarounds for the Vulkan driver of Qualcomm Adreno GPUs (Meta Quest 3, Adreno 740,
// driver 512.837.9), found by Cyngine reducing its shaders on the device:
//  - its shader compiler crashes (SIGSEGV in libllvm-qgl.so, inside vkCreateComputePipelines) on any
//    module that declares a pointer type with OpTypeForwardPointer. Slang declares one for every
//    buffer-device-address pointer to a struct, recursive or not;
//  - it refuses (VK_ERROR_UNKNOWN) OpPtrAccessChain on such a pointer when the element index is not
//    a constant and a member past offset 0 is then reached. The same address computed explicitly
//    (OpConvertPtrToU, OpIMul, OpIAdd, OpConvertUToPtr) compiles;
//  - an element of a Function array variable read at a dynamic index comes back wrong (the
//    cascade matrices of the deferred shadows: no shadow at all), as constant tables did;
//  - ray queries read the acceleration-structure descriptor at the very start of set 0, whatever
//    its binding: the structure is reached only when its binding has the lowest number of the set.

#include "cyveyl/core/Types.h"
#include "cyveyl/rhi/BindlessHeap.h"

#include <span>
#include <vector>

namespace cyveyl::rhi::vk::spirv {

/// True when `module` declares a forward pointer and the module could be rewritten without one:
/// `rewritten` then holds the same module, its types, constants and global variables reordered so
/// that each is declared before it is used. False (and `rewritten` untouched) when the module has
/// no forward pointer, has a recursive pointer type, or holds a global instruction this rewrite
/// does not know (debug lines, extended instructions): the module is then used as it is.
[[nodiscard]] bool withoutForwardPointers(std::span<const u32> module, std::vector<u32>& rewritten);

/// True when `module` indexes a physical-storage-buffer pointer to a struct with OpPtrAccessChain
/// (or OpInBoundsPtrAccessChain): `rewritten` then holds the module with each such chain computed
/// as an address (base + element * ArrayStride, in 64-bit integers) followed by OpAccessChain for
/// the remaining indexes. Adds the Int64 capability and a 64-bit unsigned type when missing. A chain
/// whose base type, stride or element type is not known is left as it is.
[[nodiscard]] bool withExplicitAddresses(std::span<const u32> module, std::vector<u32>& rewritten);

/// True when `module` copies a constant into a Function variable that is then only read: Slang does
/// so at each dynamic index into a `static const` array, and inlining multiplies the copies (the
/// furnace kernel of OpenPbrBsdf held 216 copies of 1 KiB tables, 241 KB per invocation). Adreno
/// then loses or swaps the stores of some invocations of a workgroup and runs three times slower.
/// `rewritten` holds the module with one Private variable per such constant, initialized with it,
/// in place of the copies; a variable that copies a row loaded from such a table (and is read only
/// after that store, in its block) becomes the access chain the row was loaded from.
[[nodiscard]] bool withSharedConstantTables(std::span<const u32> module, std::vector<u32>& rewritten);

/// True when `module` loads an element of a Function array variable (2 to 8 elements) through an
/// access chain whose one index is not a constant, the chain used by loads only: `rewritten` then
/// holds the module with each such load replaced by the loads of every element at a constant index
/// and OpSelect on the index. Adreno reads those arrays right at constant indexes. Needs SPIR-V 1.4
/// (OpSelect on composites): an older module is left as it is.
[[nodiscard]] bool withSelectedArrayElements(std::span<const u32> module, std::vector<u32>& rewritten);

/// The bindless binding number used on Adreno for `binding`: acceleration structures first (0), the
/// bindings before them moved up by one. VulkanBindlessHeap numbers its set the same way there.
[[nodiscard]] constexpr u32 accelerationStructuresFirstBinding(u32 binding) noexcept {
    if (binding == kBindlessAccelerationStructuresBinding) {
        return 0u;
    }
    return binding < kBindlessAccelerationStructuresBinding ? binding + 1u : binding;
}

/// True when `module` decorates a variable of descriptor set 0 with a binding that
/// accelerationStructuresFirstBinding() moves: `rewritten` then holds the module with those
/// Binding decorations renumbered.
[[nodiscard]] bool withAccelerationStructuresFirst(std::span<const u32> module,
                                                   std::vector<u32>& rewritten);

/// The five, in order: what the Adreno compiler is given. False when none changed the module.
[[nodiscard]] bool adaptForAdreno(std::span<const u32> module, std::vector<u32>& rewritten);

} // namespace cyveyl::rhi::vk::spirv
