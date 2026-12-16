#include "rhi/vulkan/AdrenoSpirv.h"

#include <unordered_map>

namespace cyveyl::rhi::vk::spirv {

namespace {

constexpr u32 kMagic = 0x07230203u;
constexpr u32 kHeaderWords = 5u;

// Opcodes of the global section this rewrite knows.
constexpr u32 kOpUndef = 1u;
constexpr u32 kOpTypeVoid = 19u;
constexpr u32 kOpTypeBool = 20u;
constexpr u32 kOpTypeInt = 21u;
constexpr u32 kOpTypeFloat = 22u;
constexpr u32 kOpTypeVector = 23u;
constexpr u32 kOpTypeMatrix = 24u;
constexpr u32 kOpTypeImage = 25u;
constexpr u32 kOpTypeSampler = 26u;
constexpr u32 kOpTypeSampledImage = 27u;
constexpr u32 kOpTypeArray = 28u;
constexpr u32 kOpTypeRuntimeArray = 29u;
constexpr u32 kOpTypeStruct = 30u;
constexpr u32 kOpTypeOpaque = 31u;
constexpr u32 kOpTypePointer = 32u;
constexpr u32 kOpTypeFunction = 33u;
constexpr u32 kOpTypeForwardPointer = 39u;
constexpr u32 kOpConstantTrue = 41u;
constexpr u32 kOpConstantFalse = 42u;
constexpr u32 kOpConstant = 43u;
constexpr u32 kOpConstantComposite = 44u;
constexpr u32 kOpConstantSampler = 45u;
constexpr u32 kOpConstantNull = 46u;
constexpr u32 kOpSpecConstantTrue = 48u;
constexpr u32 kOpSpecConstantFalse = 49u;
constexpr u32 kOpSpecConstant = 50u;
constexpr u32 kOpSpecConstantComposite = 51u;
constexpr u32 kOpSpecConstantOp = 52u;
constexpr u32 kOpFunction = 54u;
constexpr u32 kOpVariable = 59u;
constexpr u32 kOpTypeCooperativeMatrixKHR = 4456u;
constexpr u32 kOpTypeRayQueryKHR = 4472u;
constexpr u32 kOpTypeAccelerationStructureKHR = 5341u;

struct Instruction {
    u32 offset = 0u; // in words, from the start of the module
    u32 count = 0u;
};

[[nodiscard]] bool isGlobalStart(u32 op) noexcept {
    return (op >= kOpTypeVoid && op <= kOpTypeForwardPointer) || op == kOpUndef ||
           (op >= kOpConstantTrue && op <= kOpSpecConstantOp) || op == kOpVariable ||
           op == kOpTypeCooperativeMatrixKHR || op == kOpTypeRayQueryKHR ||
           op == kOpTypeAccelerationStructureKHR;
}

/// The result id of a global instruction, and the ids among its operands (literals left out:
/// a storage class or a bit width may have the value of an id). False for an unknown opcode.
[[nodiscard]] bool describe(std::span<const u32> w, u32& result, std::vector<u32>& uses) {
    uses.clear();
    const u32 op = w[0] & 0xFFFFu;
    const usize n = w.size();
    auto take = [&](usize from, usize to) {
        for (usize i = from; i < to && i < n; ++i) {
            uses.push_back(w[i]);
        }
    };
    switch (op) {
    case kOpTypeVoid:
    case kOpTypeBool:
    case kOpTypeInt:
    case kOpTypeFloat:
    case kOpTypeSampler:
    case kOpTypeOpaque:
    case kOpTypeRayQueryKHR:
    case kOpTypeAccelerationStructureKHR:
        result = n > 1 ? w[1] : 0u;
        return n > 1;
    case kOpTypeVector:
    case kOpTypeMatrix:
    case kOpTypeImage:
    case kOpTypeSampledImage:
    case kOpTypeRuntimeArray:
        result = n > 1 ? w[1] : 0u;
        take(2, 3);
        return n > 2;
    case kOpTypeArray:
        result = n > 1 ? w[1] : 0u;
        take(2, 4);
        return n > 3;
    case kOpTypeStruct:
    case kOpTypeFunction:
        result = n > 1 ? w[1] : 0u;
        take(2, n);
        return n > 1;
    case kOpTypeCooperativeMatrixKHR:
        result = n > 1 ? w[1] : 0u;
        take(2, n);
        return n > 1;
    case kOpTypePointer:
        result = n > 1 ? w[1] : 0u;
        take(3, 4);
        return n > 3;
    case kOpUndef:
    case kOpConstantTrue:
    case kOpConstantFalse:
    case kOpConstant:
    case kOpConstantSampler:
    case kOpConstantNull:
    case kOpSpecConstantTrue:
    case kOpSpecConstantFalse:
    case kOpSpecConstant:
        result = n > 2 ? w[2] : 0u;
        take(1, 2);
        return n > 2;
    case kOpConstantComposite:
    case kOpSpecConstantComposite:
        result = n > 2 ? w[2] : 0u;
        take(1, 2);
        take(3, n);
        return n > 2;
    case kOpSpecConstantOp:
        result = n > 3 ? w[2] : 0u;
        take(1, 2);
        take(4, n);
        return n > 3;
    case kOpVariable:
        result = n > 3 ? w[2] : 0u;
        take(1, 2);
        take(4, 5);
        return n > 3;
    default:
        return false;
    }
}

} // namespace

bool withoutForwardPointers(std::span<const u32> module, std::vector<u32>& rewritten) {
    if (module.size() <= kHeaderWords || module[0] != kMagic) {
        return false;
    }
    std::vector<Instruction> all;
    for (usize at = kHeaderWords; at < module.size();) {
        const u32 count = module[at] >> 16u;
        if (count == 0u || at + count > module.size()) {
            return false;
        }
        all.push_back({static_cast<u32>(at), count});
        at += count;
    }
    auto opOf = [&](const Instruction& i) { return module[i.offset] & 0xFFFFu; };
    usize first = 0;
    while (first < all.size() && !isGlobalStart(opOf(all[first]))) {
        ++first;
    }
    usize end = first;
    while (end < all.size() && opOf(all[end]) != kOpFunction) {
        ++end;
    }

    // The global instructions without the forward pointers, with what each uses.
    std::vector<Instruction> globals;
    std::vector<std::vector<u32>> uses;
    std::unordered_map<u32, usize> definedAt;
    bool forward = false;
    std::vector<u32> operands;
    for (usize i = first; i < end; ++i) {
        if (opOf(all[i]) == kOpTypeForwardPointer) {
            forward = true;
            continue;
        }
        u32 result = 0u;
        if (!describe(module.subspan(all[i].offset, all[i].count), result, operands)) {
            return false;
        }
        definedAt[result] = globals.size();
        globals.push_back(all[i]);
        uses.push_back(operands);
    }
    if (!forward) {
        return false;
    }

    // Depth-first, in the order of the module: each declaration after the ones it uses.
    enum class Mark : u8 { None, Open, Done };
    std::vector<Mark> marks(globals.size(), Mark::None);
    std::vector<usize> order;
    order.reserve(globals.size());
    struct Frame {
        usize index;
        usize next;
    };
    std::vector<Frame> stack;
    for (usize root = 0; root < globals.size(); ++root) {
        if (marks[root] != Mark::None) {
            continue;
        }
        stack.push_back({root, 0u});
        marks[root] = Mark::Open;
        while (!stack.empty()) {
            Frame& top = stack.back();
            if (top.next < uses[top.index].size()) {
                const u32 id = uses[top.index][top.next++];
                const auto found = definedAt.find(id);
                if (found == definedAt.end() || found->second == top.index) {
                    continue;
                }
                const usize dep = found->second;
                if (marks[dep] == Mark::Open) {
                    return false; // a recursive pointer type: it needs its forward pointer
                }
                if (marks[dep] == Mark::None) {
                    marks[dep] = Mark::Open;
                    stack.push_back({dep, 0u});
                }
                continue;
            }
            marks[top.index] = Mark::Done;
            order.push_back(top.index);
            stack.pop_back();
        }
    }

    rewritten.clear();
    rewritten.reserve(module.size());
    rewritten.insert(rewritten.end(), module.begin(), module.begin() + all[first].offset);
    for (const usize index : order) {
        const Instruction& i = globals[index];
        rewritten.insert(rewritten.end(), module.begin() + i.offset, module.begin() + i.offset + i.count);
    }
    if (end < all.size()) {
        rewritten.insert(rewritten.end(), module.begin() + all[end].offset, module.end());
    }
    return true;
}

namespace {

constexpr u32 kOpCapability = 17u;
constexpr u32 kOpDecorate = 71u;
constexpr u32 kOpConvertPtrToU = 117u;
constexpr u32 kOpUConvert = 113u;
constexpr u32 kOpSConvert = 114u;
constexpr u32 kOpConvertUToPtr = 120u;
constexpr u32 kOpIAdd = 128u;
constexpr u32 kOpIMul = 132u;
constexpr u32 kOpAccessChain = 65u;
constexpr u32 kOpPtrAccessChain = 67u;
constexpr u32 kOpInBoundsPtrAccessChain = 70u;
constexpr u32 kCapabilityInt64 = 11u;
constexpr u32 kDecorationArrayStride = 6u;
constexpr u32 kStoragePhysicalStorageBuffer = 5349u;

/// Opcodes whose result type is word 1 and result id word 2: enough to know the type of a pointer
/// that is indexed and of the index (loads, chains, arithmetic, conversions, comparisons, bit
/// operations, atomics, phi, extended instructions, subgroup operations, ray query reads). An
/// opcode missing here only leaves a chain as it is.
[[nodiscard]] bool hasTypedResult(u32 op) noexcept {
    switch (op) {
    case 1u:    // OpUndef
    case 12u:   // OpExtInst
    case 43u:   // OpConstant
    case 50u:   // OpSpecConstant
    case 61u:   // OpLoad
    case 65u:   // OpAccessChain
    case 66u:   // OpInBoundsAccessChain
    case 67u:   // OpPtrAccessChain
    case 70u:   // OpInBoundsPtrAccessChain
    case 227u:  // OpAtomicLoad
    case 245u:  // OpPhi
    case 400u:  // OpCopyLogical
    case 4421u: // OpSubgroupBallotKHR
    case 4477u: // OpRayQueryProceedKHR
    case 4479u: // OpRayQueryGetIntersectionTypeKHR
        return true;
    default:
        break;
    }
    return (op >= 77u && op <= 83u)       // vector and composite operations
           || (op >= 109u && op <= 215u)  // conversions, arithmetic, logic, comparisons, bits, derivatives
           || (op >= 229u && op <= 242u)  // atomics that return a value (not OpAtomicStore, 228)
           || (op >= 333u && op <= 366u)  // OpGroupNonUniform*
           || (op >= 6016u && op <= 6032u); // OpRayQueryGet*KHR
}

[[nodiscard]] u32 word(u32 count, u32 op) noexcept { return (count << 16u) | op; }

} // namespace

bool withExplicitAddresses(std::span<const u32> module, std::vector<u32>& rewritten) {
    if (module.size() <= kHeaderWords || module[0] != kMagic) {
        return false;
    }
    std::vector<Instruction> all;
    for (usize at = kHeaderWords; at < module.size();) {
        const u32 count = module[at] >> 16u;
        if (count == 0u || at + count > module.size()) {
            return false;
        }
        all.push_back({static_cast<u32>(at), count});
        at += count;
    }
    auto opOf = [&](const Instruction& i) { return module[i.offset] & 0xFFFFu; };
    auto at = [&](const Instruction& i, u32 k) { return k < i.count ? module[i.offset + k] : 0u; };

    std::unordered_map<u32, u32> structs;     // struct id -> 1
    std::unordered_map<u32, u32> intWidth;    // int type id -> width
    std::unordered_map<u32, u32> intSigned;   // int type id -> signedness
    std::unordered_map<u32, u32> psbPointee;  // physical-storage-buffer pointer type -> pointee
    std::unordered_map<u32, u32> arrayStride; // id -> ArrayStride
    std::unordered_map<u32, u32> typeOf;      // result id -> result type
    bool hasInt64 = false;
    u32 u64 = 0u;
    for (usize k = 0; k < all.size(); ++k) {
        const Instruction& i = all[k];
        const u32 op = opOf(i);
        if (op == kOpCapability && at(i, 1) == kCapabilityInt64) {
            hasInt64 = true;
        } else if (op == kOpTypeStruct) {
            structs[at(i, 1)] = 1u;
        } else if (op == kOpTypeInt && i.count >= 4u) {
            intWidth[at(i, 1)] = at(i, 2);
            intSigned[at(i, 1)] = at(i, 3);
            if (at(i, 2) == 64u && at(i, 3) == 0u && u64 == 0u) {
                u64 = at(i, 1);
            }
        } else if (op == kOpTypePointer && at(i, 2) == kStoragePhysicalStorageBuffer) {
            psbPointee[at(i, 1)] = at(i, 3);
        } else if (op == kOpDecorate && at(i, 2) == kDecorationArrayStride && i.count >= 4u) {
            arrayStride[at(i, 1)] = at(i, 3);
        }
        if (hasTypedResult(op) && i.count > 2u) {
            typeOf[at(i, 2)] = at(i, 1);
        }
    }

    u32 bound = module[3];
    std::vector<u32> globals; // the 64-bit type and the strides, placed before the first function
    if (u64 == 0u) {
        u64 = bound++;
        globals.insert(globals.end(), {word(4u, kOpTypeInt), u64, 64u, 0u});
    }
    std::unordered_map<u32, u32> strideConstant;
    std::vector<u32> body;
    body.reserve(module.size() + 64u);
    u32 changed = 0u;
    for (usize k = 0; k < all.size(); ++k) {
        const Instruction& i = all[k];
        const u32 op = opOf(i);
        if ((op == kOpPtrAccessChain || op == kOpInBoundsPtrAccessChain) && i.count >= 5u) {
            const u32 resultType = at(i, 1);
            const u32 result = at(i, 2);
            const u32 base = at(i, 3);
            const u32 element = at(i, 4);
            const auto baseType = typeOf.find(base);
            const auto pointee = baseType != typeOf.end() ? psbPointee.find(baseType->second) : psbPointee.end();
            const auto stride = baseType != typeOf.end() ? arrayStride.find(baseType->second) : arrayStride.end();
            const auto elementType = typeOf.find(element);
            const bool known = pointee != psbPointee.end() && structs.contains(pointee->second) &&
                               stride != arrayStride.end() && elementType != typeOf.end() &&
                               intWidth.contains(elementType->second);
            if (known) {
                const u32 strideBytes = stride->second;
                auto constant = strideConstant.find(strideBytes);
                if (constant == strideConstant.end()) {
                    constant = strideConstant.emplace(strideBytes, bound++).first;
                    globals.insert(globals.end(), {word(5u, kOpConstant), u64, constant->second, strideBytes, 0u});
                }
                const u32 address = bound++;
                body.insert(body.end(), {word(4u, kOpConvertPtrToU), u64, address, base});
                u32 index = element;
                if (intWidth[elementType->second] != 64u) {
                    index = bound++;
                    const u32 convert = intSigned[elementType->second] != 0u ? kOpSConvert : kOpUConvert;
                    body.insert(body.end(), {word(4u, convert), u64, index, element});
                }
                const u32 offset = bound++;
                const u32 sum = bound++;
                body.insert(body.end(), {word(5u, kOpIMul), u64, offset, index, constant->second});
                body.insert(body.end(), {word(5u, kOpIAdd), u64, sum, address, offset});
                const u32 rest = i.count - 5u;
                if (rest == 0u) {
                    body.insert(body.end(), {word(4u, kOpConvertUToPtr), resultType, result, sum});
                } else {
                    const u32 pointer = bound++;
                    body.insert(body.end(), {word(4u, kOpConvertUToPtr), baseType->second, pointer, sum});
                    body.insert(body.end(), {word(4u + rest, kOpAccessChain), resultType, result, pointer});
                    body.insert(body.end(), module.begin() + i.offset + 5u, module.begin() + i.offset + i.count);
                }
                ++changed;
                continue;
            }
        }
        body.insert(body.end(), module.begin() + i.offset, module.begin() + i.offset + i.count);
    }
    if (changed == 0u) {
        return false;
    }
    // The 64-bit type and the stride constants are known only once every chain is met: they go in
    // now, before the first function, after the global declarations of the module.
    rewritten.clear();
    rewritten.reserve(body.size() + globals.size() + 2u);
    rewritten.insert(rewritten.end(), module.begin(), module.begin() + kHeaderWords);
    rewritten[3] = bound;
    if (!hasInt64) {
        rewritten.insert(rewritten.end(), {word(2u, kOpCapability), kCapabilityInt64});
    }
    bool placed = false;
    for (usize w = 0; w < body.size();) {
        const u32 count = body[w] >> 16u;
        const u32 op = body[w] & 0xFFFFu;
        if (op == kOpFunction && !placed) {
            rewritten.insert(rewritten.end(), globals.begin(), globals.end());
            placed = true;
        }
        rewritten.insert(rewritten.end(), body.begin() + w, body.begin() + w + count);
        w += count;
    }
    return true;
}

namespace {

constexpr u32 kOpName = 5u;
constexpr u32 kOpMemberName = 6u;
constexpr u32 kOpEntryPoint = 15u;
constexpr u32 kOpLoad = 61u;
constexpr u32 kOpStore = 62u;
constexpr u32 kOpInBoundsAccessChain = 66u;
constexpr u32 kOpLabel = 248u;
constexpr u32 kStorageFunction = 7u;
constexpr u32 kStoragePrivate = 6u;

[[nodiscard]] bool isConstant(u32 op) noexcept {
    return op == kOpConstantTrue || op == kOpConstantFalse || op == kOpConstant || op == kOpConstantComposite ||
           op == kOpConstantNull;
}

/// The module cut into instructions; false when a word count runs past its end.
[[nodiscard]] bool split(std::span<const u32> module, std::vector<Instruction>& all) {
    all.clear();
    for (usize at = kHeaderWords; at < module.size();) {
        const u32 count = module[at] >> 16u;
        if (count == 0u || at + count > module.size()) {
            return false;
        }
        all.push_back({static_cast<u32>(at), count});
        at += count;
    }
    return true;
}

/// Function variables that are only read through loads and access chains, apart from one store
/// that `storeAccepted` approves; for each, the instruction index of that store and its value.
struct ReadOnlyCopy {
    usize store = 0u;
    u32 value = 0u;
    bool rejected = false;
    bool stored = false;
};

/// Finds the read-only copies of `module`. `storeAccepted(storeIndex, value)` says whether a store
/// into the variable itself (not through a chain) may be the one store. `usesInStoreBlock` also
/// rejects a variable read in another block than its store, or before it.
[[nodiscard]] std::unordered_map<u32, ReadOnlyCopy> findReadOnlyCopies(
    std::span<const u32> module, const std::vector<Instruction>& all, bool usesInStoreBlock,
    const auto& storeAccepted) {
    auto opOf = [&](const Instruction& i) { return module[i.offset] & 0xFFFFu; };
    auto at = [&](const Instruction& i, u32 k) { return k < i.count ? module[i.offset + k] : 0u; };
    std::unordered_map<u32, ReadOnlyCopy> copies;
    for (const Instruction& i : all) {
        if (opOf(i) == kOpVariable && i.count == 4u && at(i, 3) == kStorageFunction) {
            copies[at(i, 2)] = {};
        }
    }
    if (copies.empty()) {
        return copies;
    }
    std::unordered_map<u32, u32> root; // a copy, or a chain into one -> the copy
    for (const auto& entry : copies) {
        root[entry.first] = entry.first;
    }
    std::unordered_map<u32, usize> blockOf; // copy -> block of its store
    usize block = 0u;
    for (usize k = 0; k < all.size(); ++k) {
        const Instruction& i = all[k];
        const u32 op = opOf(i);
        if (op == kOpLabel) {
            block = k;
            continue;
        }
        if (op == kOpVariable && copies.contains(at(i, 2))) {
            continue;
        }
        if (op == kOpName || op == kOpMemberName || op == kOpDecorate) {
            continue;
        }
        if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && root.contains(at(i, 3))) {
            const u32 copy = root[at(i, 3)];
            root[at(i, 2)] = copy;
            if (usesInStoreBlock && at(i, 3) == copy) {
                ReadOnlyCopy& c = copies[copy];
                c.rejected = c.rejected || !c.stored || blockOf[copy] != block;
            }
            for (u32 w = 4u; w < i.count; ++w) {
                if (root.contains(at(i, w))) {
                    copies[root[at(i, w)]].rejected = true;
                }
            }
            continue;
        }
        if (op == kOpLoad && root.contains(at(i, 3))) {
            const u32 copy = root[at(i, 3)];
            if (usesInStoreBlock && at(i, 3) == copy) {
                ReadOnlyCopy& c = copies[copy];
                c.rejected = c.rejected || !c.stored || blockOf[copy] != block;
            }
            continue;
        }
        if (op == kOpStore && root.contains(at(i, 1))) {
            const u32 copy = root[at(i, 1)];
            ReadOnlyCopy& c = copies[copy];
            if (at(i, 1) != copy || c.stored || !storeAccepted(k, at(i, 2))) {
                c.rejected = true;
            } else {
                c.stored = true;
                c.store = k;
                c.value = at(i, 2);
                blockOf[copy] = block;
            }
            if (root.contains(at(i, 2))) {
                copies[root[at(i, 2)]].rejected = true;
            }
            continue;
        }
        // Any other mention (a call, a phi, a copy, a debug instruction) keeps the variable. Literal
        // operands may match an id by chance: that only keeps a variable that could have gone.
        for (u32 w = 1u; w < i.count; ++w) {
            const auto found = root.find(at(i, w));
            if (found != root.end()) {
                copies[found->second].rejected = true;
            }
        }
    }
    for (auto it = copies.begin(); it != copies.end();) {
        if (it->second.rejected || !it->second.stored) {
            it = copies.erase(it);
        } else {
            ++it;
        }
    }
    return copies;
}

} // namespace

bool withSharedConstantTables(std::span<const u32> module, std::vector<u32>& rewritten) {
    if (module.size() <= kHeaderWords || module[0] != kMagic) {
        return false;
    }
    std::vector<Instruction> all;
    if (!split(module, all)) {
        return false;
    }
    auto opOf = [&](const Instruction& i) { return module[i.offset] & 0xFFFFu; };
    auto at = [&](const Instruction& i, u32 k) { return k < i.count ? module[i.offset + k] : 0u; };

    struct PointerType {
        u32 storage = 0u;
        u32 pointee = 0u;
    };
    std::unordered_map<u32, PointerType> pointers;
    std::unordered_map<u32, u32> privatePointer; // pointee -> Private pointer type
    std::unordered_map<u32, u32> constants;      // constant id -> 1
    for (const Instruction& i : all) {
        const u32 op = opOf(i);
        if (op == kOpTypePointer && i.count >= 4u) {
            pointers[at(i, 1)] = {at(i, 2), at(i, 3)};
            if (at(i, 2) == kStoragePrivate) {
                privatePointer.emplace(at(i, 3), at(i, 1));
            }
        } else if (isConstant(op) && i.count >= 3u) {
            constants[at(i, 2)] = 1u;
        }
    }

    // 1. Copies of a constant: one Private table per constant, initialized with it.
    const auto tables = findReadOnlyCopies(module, all, false,
                                           [&](usize, u32 value) { return constants.contains(value); });
    if (tables.empty()) {
        return false;
    }
    u32 bound = module[3];
    std::vector<u32> globals; // new pointer types, then the tables: before the first function
    std::vector<u32> tableVariables;
    auto privatePointerTo = [&](u32 pointee) {
        auto found = privatePointer.find(pointee);
        if (found == privatePointer.end()) {
            found = privatePointer.emplace(pointee, bound++).first;
            globals.insert(globals.end(), {word(4u, kOpTypePointer), found->second, kStoragePrivate, pointee});
        }
        return found->second;
    };
    std::unordered_map<u32, u32> tableOf; // constant -> Private table
    std::unordered_map<u32, u32> replace; // copy -> table
    std::vector<u32> tableWords;
    // Types and ids in a fixed order (the order of the module), so the output does not depend on
    // the iteration order of the maps.
    for (const Instruction& i : all) {
        if (opOf(i) != kOpVariable || !tables.contains(at(i, 2))) {
            continue;
        }
        const u32 value = tables.at(at(i, 2)).value;
        u32& table = tableOf[value];
        if (table == 0u) {
            const u32 type = privatePointerTo(pointers[at(i, 1)].pointee);
            table = bound++;
            tableWords.insert(tableWords.end(), {word(5u, kOpVariable), type, table, kStoragePrivate, value});
            tableVariables.push_back(table);
        }
        replace[at(i, 2)] = table;
    }

    // 2. Copies of a row read from a table (Slang loads the row, stores it in a variable, then
    // indexes that): each becomes the chain it was loaded from, when it is read only after the store
    // and in its block, where that chain is defined.
    std::unordered_map<u32, u32> chainRoot; // chain id -> table, for chains into a table
    std::unordered_map<u32, u32> loadedFrom;
    for (const Instruction& i : all) {
        const u32 op = opOf(i);
        if (op == kOpAccessChain || op == kOpInBoundsAccessChain) {
            const u32 base = at(i, 3);
            const auto copy = replace.find(base);
            if (copy != replace.end()) {
                chainRoot[at(i, 2)] = copy->second;
            } else if (chainRoot.contains(base)) {
                chainRoot[at(i, 2)] = chainRoot[base];
            }
        } else if (op == kOpLoad) {
            loadedFrom[at(i, 2)] = at(i, 3);
        }
    }
    const auto rows = findReadOnlyCopies(module, all, true, [&](usize, u32 value) {
        const auto from = loadedFrom.find(value);
        return from != loadedFrom.end() && chainRoot.contains(from->second);
    });
    std::unordered_map<u32, u32> rowChain; // row copy -> the chain into a table it was loaded from
    for (const auto& [copy, info] : rows) {
        if (!tables.contains(copy)) {
            rowChain[copy] = loadedFrom[info.value];
        }
    }

    std::vector<u32> body;
    body.reserve(module.size());
    std::unordered_map<u32, u32> privateChains; // chains given a Private pointer type -> 1
    for (const Instruction& i : all) {
        const u32 op = opOf(i);
        const auto* words = module.data() + i.offset;
        const bool removedVariable = op == kOpVariable && (replace.contains(at(i, 2)) || rowChain.contains(at(i, 2)));
        const bool removedStore = op == kOpStore && (replace.contains(at(i, 1)) || rowChain.contains(at(i, 1)));
        const bool removedName = (op == kOpName || op == kOpDecorate) &&
                                 (replace.contains(at(i, 1)) || rowChain.contains(at(i, 1)));
        if (removedVariable || removedStore || removedName) {
            continue;
        }
        if (op == kOpAccessChain || op == kOpInBoundsAccessChain) {
            const u32 base = at(i, 3);
            u32 newBase = base;
            if (const auto table = replace.find(base); table != replace.end()) {
                newBase = table->second;
            } else if (const auto row = rowChain.find(base); row != rowChain.end()) {
                newBase = row->second;
            }
            // Definitions come before their uses outside phis, so a chain on a rewritten chain is
            // always met after it.
            if (newBase != base || privateChains.contains(base)) {
                const auto pointer = pointers.find(at(i, 1));
                if (pointer == pointers.end()) {
                    return false; // a chain whose result type is unknown: leave the module
                }
                privateChains[at(i, 2)] = 1u;
                body.insert(body.end(), {words[0], privatePointerTo(pointer->second.pointee), at(i, 2), newBase});
                body.insert(body.end(), words + 4, words + i.count);
                continue;
            }
        }
        if (op == kOpLoad) {
            const u32 pointer = at(i, 3);
            u32 newPointer = pointer;
            if (const auto table = replace.find(pointer); table != replace.end()) {
                newPointer = table->second;
            } else if (const auto row = rowChain.find(pointer); row != rowChain.end()) {
                newPointer = row->second;
            }
            if (newPointer != pointer) {
                body.insert(body.end(), words, words + i.count);
                body[body.size() - i.count + 3u] = newPointer;
                continue;
            }
        }
        body.insert(body.end(), words, words + i.count);
    }

    // Since SPIR-V 1.4 an entry point lists every global variable it uses: the tables join each
    // entry point's interface (a variable listed and not used is allowed).
    const bool listGlobals = module[1] >= 0x00010400u;
    rewritten.clear();
    rewritten.reserve(body.size() + globals.size() + tableWords.size() + 8u);
    rewritten.insert(rewritten.end(), module.begin(), module.begin() + kHeaderWords);
    rewritten[3] = bound;
    bool placed = false;
    for (usize w = 0; w < body.size();) {
        const u32 count = body[w] >> 16u;
        const u32 op = body[w] & 0xFFFFu;
        if (op == kOpFunction && !placed) {
            rewritten.insert(rewritten.end(), globals.begin(), globals.end());
            rewritten.insert(rewritten.end(), tableWords.begin(), tableWords.end());
            placed = true;
        }
        if (op == kOpEntryPoint && listGlobals) {
            const usize start = rewritten.size();
            rewritten.insert(rewritten.end(), body.begin() + w, body.begin() + w + count);
            rewritten.insert(rewritten.end(), tableVariables.begin(), tableVariables.end());
            rewritten[start] = word(count + static_cast<u32>(tableVariables.size()), kOpEntryPoint);
        } else {
            rewritten.insert(rewritten.end(), body.begin() + w, body.begin() + w + count);
        }
        w += count;
    }
    return true;
}

bool withSelectedArrayElements(std::span<const u32> module, std::vector<u32>& rewritten) {
    constexpr u32 kOpFunctionParameter = 55u;
    constexpr u32 kOpSelect = 169u;
    constexpr u32 kOpIEqual = 170u;
    constexpr u32 kMaxElements = 8u;
    if (module.size() <= kHeaderWords || module[0] != kMagic || module[1] < 0x00010400u) {
        return false;
    }
    std::vector<Instruction> all;
    if (!split(module, all)) {
        return false;
    }
    auto at = [&](const Instruction& i, u32 k) { return module[i.offset + k]; };

    struct Scalar {
        u32 type = 0u;
        u32 value = 0u;
    };
    std::unordered_map<u32, Scalar> constants;                       // 32-bit OpConstant
    std::unordered_map<u32, u32> int32Types;                         // OpTypeInt 32 -> signedness
    std::unordered_map<u32, std::pair<u32, u32>> arrays;             // type -> (element, length id)
    std::unordered_map<u32, std::pair<u32, u32>> pointers;           // type -> (storage, pointee)
    std::unordered_map<u32, u32> functionVariables;                  // variable -> pointer type
    std::unordered_map<u32, u32> typeOf;                             // result id -> type
    std::unordered_map<u32, u32> mentions;                           // id -> words naming it
    std::unordered_map<u32, u32> loadsThrough;                       // pointer -> loads through it
    u32 boolType = 0u;
    for (const Instruction& i : all) {
        const u32 op = at(i, 0) & 0xFFFFu;
        if (op == kOpTypeBool && i.count >= 2u) {
            boolType = at(i, 1);
        } else if (op == kOpTypeInt && i.count >= 4u && at(i, 2) == 32u) {
            int32Types[at(i, 1)] = at(i, 3);
        } else if (op == kOpConstant && i.count == 4u) {
            constants[at(i, 2)] = {at(i, 1), at(i, 3)};
        } else if (op == kOpTypeArray && i.count >= 4u) {
            arrays[at(i, 1)] = {at(i, 2), at(i, 3)};
        } else if (op == kOpTypePointer && i.count >= 4u) {
            pointers[at(i, 1)] = {at(i, 2), at(i, 3)};
        } else if (op == kOpVariable && i.count >= 4u && at(i, 3) == kStorageFunction) {
            functionVariables[at(i, 2)] = at(i, 1);
        }
        if ((hasTypedResult(op) || op == kOpFunctionParameter || op == kOpVariable) && i.count >= 3u) {
            typeOf[at(i, 2)] = at(i, 1);
        }
        if (op == kOpLoad && i.count >= 4u) {
            ++loadsThrough[at(i, 3)];
        }
        if (op != kOpName && op != kOpMemberName) {
            for (u32 k = 1u; k < i.count; ++k) {
                ++mentions[at(i, k)];
            }
        }
    }

    // The chains to remove: one non-constant index into a small Function array, used by loads only
    // (an id also met as a literal elsewhere is counted as a use: the chain is then kept).
    struct Chain {
        u32 variable = 0u;
        u32 pointerType = 0u; // of one element
        u32 index = 0u;
        u32 length = 0u;
    };
    std::unordered_map<u32, Chain> chains;
    for (const Instruction& i : all) {
        const u32 op = at(i, 0) & 0xFFFFu;
        if ((op != kOpAccessChain && op != kOpInBoundsAccessChain) || i.count != 5u) {
            continue;
        }
        const u32 result = at(i, 2);
        const u32 base = at(i, 3);
        const u32 index = at(i, 4);
        const auto variable = functionVariables.find(base);
        if (variable == functionVariables.end() || constants.contains(index)) {
            continue;
        }
        const auto pointer = pointers.find(variable->second);
        const auto array = pointer == pointers.end() ? arrays.end() : arrays.find(pointer->second.second);
        const auto indexType = typeOf.find(index);
        if (array == arrays.end() || indexType == typeOf.end() || !int32Types.contains(indexType->second)) {
            continue;
        }
        const auto length = constants.find(array->second.second);
        if (length == constants.end() || length->second.value < 2u || length->second.value > kMaxElements) {
            continue;
        }
        const u32 loads = loadsThrough[result];
        if (loads == 0u || mentions[result] != loads + 1u) {
            continue; // used otherwise than by loads
        }
        chains[result] = {base, at(i, 1), index, length->second.value};
    }
    if (chains.empty()) {
        return false;
    }

    // Globals to add: a bool type, and the constants 0 .. length-1 of each index type.
    u32 bound = module[3];
    std::vector<u32> globals;
    if (boolType == 0u) {
        boolType = bound++;
        globals.insert(globals.end(), {word(2u, kOpTypeBool), boolType});
    }
    std::unordered_map<u64, u32> constantOf; // (type << 32 | value) -> id
    for (const auto& [id, c] : constants) {
        const u64 key = (static_cast<u64>(c.type) << 32u) | c.value;
        const auto found = constantOf.find(key);
        if (found == constantOf.end() || id < found->second) {
            constantOf[key] = id; // the lowest id: the one declared first
        }
    }
    auto constant = [&](u32 type, u32 value) {
        const u64 key = (static_cast<u64>(type) << 32u) | value;
        const auto found = constantOf.find(key);
        if (found != constantOf.end()) {
            return found->second;
        }
        const u32 id = bound++;
        globals.insert(globals.end(), {word(4u, kOpConstant), type, id, value});
        constantOf[key] = id;
        return id;
    };
    for (const auto& [result, c] : chains) {
        for (u32 k = 0u; k < c.length; ++k) {
            (void)constant(typeOf[c.index], k);
        }
    }

    std::vector<u32> body;
    body.reserve(module.size() + chains.size() * 64u);
    for (const Instruction& i : all) {
        const u32 op = at(i, 0) & 0xFFFFu;
        if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && i.count == 5u &&
            chains.contains(at(i, 2))) {
            continue;
        }
        if (op == kOpName && i.count >= 2u && chains.contains(at(i, 1))) {
            continue;
        }
        const auto chain = (op == kOpLoad && i.count >= 4u) ? chains.find(at(i, 3)) : chains.end();
        if (chain == chains.end()) {
            body.insert(body.end(), module.begin() + i.offset, module.begin() + i.offset + i.count);
            continue;
        }
        const Chain& c = chain->second;
        const u32 elementType = at(i, 1);
        const u32 result = at(i, 2);
        const u32 indexType = typeOf[c.index];
        u32 selected = 0u;
        for (u32 k = 0u; k < c.length; ++k) {
            const u32 kId = constant(indexType, k);
            const u32 element = bound++;
            const u32 loaded = bound++;
            body.insert(body.end(), {word(5u, kOpAccessChain), c.pointerType, element, c.variable, kId});
            body.insert(body.end(), {word(i.count, kOpLoad), elementType, loaded, element});
            body.insert(body.end(), module.begin() + i.offset + 4u, module.begin() + i.offset + i.count);
            if (k == 0u) {
                selected = loaded;
                continue;
            }
            const u32 equal = bound++;
            const u32 next = (k + 1u == c.length) ? result : bound++;
            body.insert(body.end(), {word(5u, kOpIEqual), boolType, equal, c.index, kId});
            body.insert(body.end(), {word(6u, kOpSelect), elementType, next, equal, loaded, selected});
            selected = next;
        }
    }

    rewritten.clear();
    rewritten.reserve(kHeaderWords + body.size() + globals.size());
    rewritten.insert(rewritten.end(), module.begin(), module.begin() + kHeaderWords);
    rewritten[3] = bound;
    bool placed = false;
    for (usize w = 0; w < body.size();) {
        const u32 count = body[w] >> 16u;
        if ((body[w] & 0xFFFFu) == kOpFunction && !placed) {
            rewritten.insert(rewritten.end(), globals.begin(), globals.end());
            placed = true;
        }
        rewritten.insert(rewritten.end(), body.begin() + w, body.begin() + w + count);
        w += count;
    }
    return placed;
}

bool withAccelerationStructuresFirst(std::span<const u32> module, std::vector<u32>& rewritten) {
    constexpr u32 kDecorationBinding = 33u;
    constexpr u32 kDecorationDescriptorSet = 34u;
    if (module.size() < kHeaderWords || module[0] != kMagic) {
        return false;
    }
    std::unordered_map<u32, u32> setOf; // decorated id -> descriptor set
    std::vector<usize> bindings;        // offsets of the OpDecorate ... Binding instructions
    for (usize w = kHeaderWords; w < module.size();) {
        const u32 count = module[w] >> 16u;
        const u32 op = module[w] & 0xFFFFu;
        if (count == 0u || w + count > module.size()) {
            return false;
        }
        if (op == kOpFunction) {
            break; // annotations come before the first function
        }
        if (op == kOpDecorate && count >= 4u) {
            if (module[w + 2u] == kDecorationDescriptorSet) {
                setOf[module[w + 1u]] = module[w + 3u];
            } else if (module[w + 2u] == kDecorationBinding) {
                bindings.push_back(w);
            }
        }
        w += count;
    }
    bool changed = false;
    for (const usize w : bindings) {
        const auto set = setOf.find(module[w + 1u]);
        if (set == setOf.end() || set->second != 0u) {
            continue;
        }
        const u32 moved = accelerationStructuresFirstBinding(module[w + 3u]);
        if (moved == module[w + 3u]) {
            continue;
        }
        if (!changed) {
            rewritten.assign(module.begin(), module.end());
            changed = true;
        }
        rewritten[w + 3u] = moved;
    }
    return changed;
}

bool adaptForAdreno(std::span<const u32> module, std::vector<u32>& rewritten) {
    std::vector<u32> current(module.begin(), module.end());
    bool changed = false;
    std::vector<u32> next;
    for (auto* rewrite : {&withoutForwardPointers, &withExplicitAddresses, &withSharedConstantTables,
                          &withSelectedArrayElements, &withAccelerationStructuresFirst}) {
        if (rewrite(current, next)) {
            current.swap(next);
            changed = true;
        }
    }
    if (changed) {
        rewritten = std::move(current);
    }
    return changed;
}

} // namespace cyveyl::rhi::vk::spirv
