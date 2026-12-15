//! A small SPIR-V module writer: the sections of a module in order, ids, and types and
//! constants made once each. Only what the shader translator uses.

use std::collections::HashMap;

pub type Id = u32;

// Opcodes.
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_EXT_INST: u16 = 12;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_MODULE_PROCESSED: u16 = 330;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_IMAGE: u16 = 25;
pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_CONSTANT_TRUE: u16 = 41;
pub const OP_CONSTANT_FALSE: u16 = 42;
pub const OP_CONSTANT: u16 = 43;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_ARRAY_LENGTH: u16 = 68;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_CONSTANT_COMPOSITE: u16 = 44;
pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_IMAGE: u16 = 100;
pub const OP_IMAGE_FETCH: u16 = 95;
pub const OP_IMAGE_GATHER: u16 = 96;
pub const OP_IMAGE_DREF_GATHER: u16 = 97;
pub const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub const OP_IMAGE_QUERY_LOD: u16 = 105;
pub const OP_IMAGE_QUERY_LEVELS: u16 = 106;
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub const OP_CONVERT_F_TO_U: u16 = 109;
pub const OP_CONVERT_F_TO_S: u16 = 110;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_BITCAST: u16 = 124;
pub const OP_F_CONVERT: u16 = 115;
pub const OP_S_NEGATE: u16 = 126;
pub const OP_F_NEGATE: u16 = 127;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_I_SUB: u16 = 130;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_F_DIV: u16 = 136;
pub const OP_LOGICAL_EQUAL: u16 = 164;
pub const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub const OP_LOGICAL_OR: u16 = 166;
pub const OP_LOGICAL_AND: u16 = 167;
pub const OP_LOGICAL_NOT: u16 = 168;
pub const OP_SELECT: u16 = 169;
pub const OP_I_EQUAL: u16 = 170;
pub const OP_I_NOT_EQUAL: u16 = 171;
pub const OP_U_GREATER_THAN: u16 = 172;
pub const OP_S_GREATER_THAN: u16 = 173;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_S_LESS_THAN: u16 = 177;
pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub const OP_F_ORD_EQUAL: u16 = 180;
pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub const OP_F_ORD_LESS_THAN: u16 = 184;
pub const OP_F_ORD_GREATER_THAN: u16 = 186;
pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub const OP_F_UNORD_EQUAL: u16 = 181;
pub const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub const OP_F_UNORD_LESS_THAN: u16 = 185;
pub const OP_F_UNORD_GREATER_THAN: u16 = 187;
pub const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
pub const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub const OP_IS_NAN: u16 = 156;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub const OP_BITWISE_OR: u16 = 197;
pub const OP_BITWISE_XOR: u16 = 198;
pub const OP_BIT_COUNT: u16 = 205;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_NOT: u16 = 200;
pub const OP_BIT_FIELD_INSERT: u16 = 201;
pub const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
pub const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
pub const OP_BIT_REVERSE: u16 = 204;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_SWITCH: u16 = 251;
pub const OP_KILL: u16 = 252;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_MEMORY_BARRIER: u16 = 225;
pub const OP_ATOMIC_EXCHANGE: u16 = 229;
pub const OP_ATOMIC_I_ADD: u16 = 234;
pub const OP_ATOMIC_S_MIN: u16 = 236;
pub const OP_ATOMIC_U_MIN: u16 = 237;
pub const OP_ATOMIC_S_MAX: u16 = 238;
pub const OP_ATOMIC_U_MAX: u16 = 239;
pub const OP_ATOMIC_AND: u16 = 240;
pub const OP_ATOMIC_OR: u16 = 241;
pub const OP_ATOMIC_XOR: u16 = 242;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub const OP_GROUP_NON_UNIFORM_QUAD_BROADCAST: u16 = 365;
pub const OP_GROUP_NON_UNIFORM_QUAD_SWAP: u16 = 366;
pub const OP_RETURN: u16 = 253;

// GLSL.std.450 instructions.
pub const GLSL_ROUND_EVEN: u32 = 2;
pub const GLSL_TRUNC: u32 = 3;
pub const GLSL_F_ABS: u32 = 4;
pub const GLSL_S_ABS: u32 = 5;
pub const GLSL_FLOOR: u32 = 8;
pub const GLSL_CEIL: u32 = 9;
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_EXP2: u32 = 29;
pub const GLSL_LOG2: u32 = 30;
pub const GLSL_SQRT: u32 = 31;
pub const GLSL_INVERSE_SQRT: u32 = 32;
pub const GLSL_U_MIN: u32 = 38;
pub const GLSL_S_MIN: u32 = 39;
pub const GLSL_U_MAX: u32 = 41;
pub const GLSL_S_MAX: u32 = 42;
pub const GLSL_F_CLAMP: u32 = 43;
pub const GLSL_U_CLAMP: u32 = 44;
pub const GLSL_S_CLAMP: u32 = 45;
pub const GLSL_FMA: u32 = 50;
pub const GLSL_PACK_HALF_2X16: u32 = 58;
pub const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub const GLSL_FIND_S_MSB: u32 = 74;
pub const GLSL_FIND_U_MSB: u32 = 75;
pub const GLSL_N_MIN: u32 = 79;
pub const GLSL_N_MAX: u32 = 80;
pub const GLSL_N_CLAMP: u32 = 81;

// Enumerants.
pub const SC_UNIFORM_CONSTANT: u32 = 0;
pub const SC_INPUT: u32 = 1;
pub const SC_OUTPUT: u32 = 3;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_FUNCTION: u32 = 7;
pub const SC_STORAGE_BUFFER: u32 = 12;
pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILT_IN: u32 = 11;
pub const DEC_INVARIANT: u32 = 18;
pub const DEC_NO_PERSPECTIVE: u32 = 13;
pub const DEC_FLAT: u32 = 14;
pub const DEC_NON_WRITABLE: u32 = 24;
pub const DEC_LOCATION: u32 = 30;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;
pub const BUILTIN_POSITION: u32 = 0;
pub const BUILTIN_NUM_WORKGROUPS: u32 = 24;
pub const BUILTIN_WORKGROUP_ID: u32 = 26;
pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
pub const BUILTIN_FRAG_COORD: u32 = 15;
pub const BUILTIN_FRONT_FACING: u32 = 17;
pub const BUILTIN_FRAG_DEPTH: u32 = 22;
pub const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub const BUILTIN_VERTEX_INDEX: u32 = 42;
pub const BUILTIN_INSTANCE_INDEX: u32 = 43;
pub const BUILTIN_BASE_VERTEX: u32 = 4424;
pub const BUILTIN_BASE_INSTANCE: u32 = 4425;
pub const MODEL_VERTEX: u32 = 0;
pub const MODEL_FRAGMENT: u32 = 4;
pub const MODEL_GL_COMPUTE: u32 = 5;
pub const MODE_LOCAL_SIZE: u32 = 17;
pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub const MODE_DEPTH_REPLACING: u32 = 12;
pub const IMAGE_OPERANDS_BIAS: u32 = 1;
pub const IMAGE_OPERANDS_LOD: u32 = 2;
pub const IMAGE_OPERANDS_CONST_OFFSET: u32 = 8;

fn string(s: &str) -> Vec<u32> {
    let mut b = s.as_bytes().to_vec();
    b.push(0);
    b.resize(b.len().div_ceil(4) * 4, 0);
    b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn push(sec: &mut Vec<u32>, op: u16, operands: &[u32]) {
    sec.push(((operands.len() as u32 + 1) << 16) | op as u32);
    sec.extend_from_slice(operands);
}

#[derive(Default)]
pub struct Module {
    next: Id,
    capabilities: Vec<u32>,
    extensions: Vec<u32>,
    imports: Vec<u32>,
    entry: Vec<u32>,
    modes: Vec<u32>,
    debug: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    /// The body of the function being written.
    pub code: Vec<u32>,
    /// Variables of the function being written (they must open its first block).
    pub locals: Vec<u32>,
    types: HashMap<Vec<u32>, Id>,
    pub glsl: Id,
}

impl Module {
    pub fn new() -> Module {
        let mut m = Module { next: 1, ..Default::default() };
        m.glsl = m.id();
        let mut ops = vec![m.glsl];
        ops.extend(string("GLSL.std.450"));
        push(&mut m.imports, OP_EXT_INST_IMPORT, &ops);
        m
    }

    pub fn id(&mut self) -> Id {
        self.next += 1;
        self.next - 1
    }

    pub fn capability(&mut self, c: u32) {
        if !self.capabilities.chunks(2).any(|w| w[1] == c) {
            push(&mut self.capabilities, OP_CAPABILITY, &[c]);
        }
    }

    pub fn extension(&mut self, name: &str) {
        push(&mut self.extensions, OP_EXTENSION, &string(name));
    }

    pub fn entry_point(&mut self, model: u32, func: Id, interface: &[Id]) {
        let mut ops = vec![model, func];
        ops.extend(string("main"));
        ops.extend_from_slice(interface);
        push(&mut self.entry, OP_ENTRY_POINT, &ops);
    }

    pub fn execution_mode(&mut self, func: Id, mode: u32) {
        push(&mut self.modes, OP_EXECUTION_MODE, &[func, mode]);
    }

    pub fn execution_mode_args(&mut self, func: Id, mode: u32, args: &[u32]) {
        let mut ops = vec![func, mode];
        ops.extend_from_slice(args);
        push(&mut self.modes, OP_EXECUTION_MODE, &ops);
    }

    /// Add a module processing record in SPIR-V's first debug section.
    pub fn module_processed(&mut self, text: &str) {
        push(&mut self.debug, OP_MODULE_PROCESSED, &string(text));
    }

    pub fn decorate(&mut self, target: Id, dec: &[u32]) {
        let mut ops = vec![target];
        ops.extend_from_slice(dec);
        push(&mut self.annotations, OP_DECORATE, &ops);
    }

    pub fn member_decorate(&mut self, target: Id, member: u32, dec: &[u32]) {
        let mut ops = vec![target, member];
        ops.extend_from_slice(dec);
        push(&mut self.annotations, OP_MEMBER_DECORATE, &ops);
    }

    /// A type or constant, made once for each distinct (opcode, operands); a constant's first
    /// operand is its type.
    fn unique(&mut self, op: u16, operands: &[u32]) -> Id {
        let mut key = vec![op as u32];
        key.extend_from_slice(operands);
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(operands);
        if matches!(op, OP_CONSTANT | OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT_COMPOSITE) {
            ops.swap(0, 1); // result type, then result
        }
        push(&mut self.globals, op, &ops);
        self.types.insert(key, id);
        id
    }

    /// A type with a result-type-less layout (`OpTypeX %id operands`) that is not shared, so it
    /// can be decorated on its own (structs, arrays with a stride).
    pub fn distinct_type(&mut self, op: u16, operands: &[u32]) -> Id {
        let id = self.id();
        let mut ops = vec![id];
        ops.extend_from_slice(operands);
        push(&mut self.globals, op, &ops);
        id
    }

    pub fn void(&mut self) -> Id {
        self.unique(OP_TYPE_VOID, &[])
    }
    pub fn bool(&mut self) -> Id {
        self.unique(OP_TYPE_BOOL, &[])
    }
    pub fn u32(&mut self) -> Id {
        self.unique(OP_TYPE_INT, &[32, 0])
    }
    pub fn i32(&mut self) -> Id {
        self.unique(OP_TYPE_INT, &[32, 1])
    }
    pub fn f32(&mut self) -> Id {
        self.unique(OP_TYPE_FLOAT, &[32])
    }
    pub fn f64(&mut self) -> Id {
        self.unique(OP_TYPE_FLOAT, &[64])
    }
    pub fn vec(&mut self, elem: Id, n: u32) -> Id {
        self.unique(OP_TYPE_VECTOR, &[elem, n])
    }
    pub fn array(&mut self, elem: Id, n: u32) -> Id {
        let len = self.const_u32(n);
        self.unique(OP_TYPE_ARRAY, &[elem, len])
    }
    pub fn ptr(&mut self, class: u32, ty: Id) -> Id {
        self.unique(OP_TYPE_POINTER, &[class, ty])
    }
    pub fn func_type(&mut self, ret: Id) -> Id {
        self.unique(OP_TYPE_FUNCTION, &[ret])
    }
    /// A sampled float image of a dimension (`depth` for comparison samplers), and its
    /// combined image-sampler type.
    pub fn image(&mut self, dim: u32, depth: bool, arrayed: bool) -> Id {
        let f = self.f32();
        self.unique(OP_TYPE_IMAGE, &[f, dim, depth as u32, arrayed as u32, 0, 1, 0])
    }

    pub fn sampled_image(&mut self, dim: u32, depth: bool, arrayed: bool) -> Id {
        let image = self.image(dim, depth, arrayed);
        self.unique(OP_TYPE_SAMPLED_IMAGE, &[image])
    }

    /// A constant vector of `n` components.
    pub fn const_vec(&mut self, ty: Id, comps: &[Id]) -> Id {
        let mut ops = vec![ty];
        ops.extend(comps);
        self.unique(OP_CONSTANT_COMPOSITE, &ops)
    }

    pub fn const_u32(&mut self, v: u32) -> Id {
        let t = self.u32();
        self.unique(OP_CONSTANT, &[t, v])
    }
    pub fn const_i32(&mut self, v: i32) -> Id {
        let t = self.i32();
        self.unique(OP_CONSTANT, &[t, v as u32])
    }
    pub fn const_f32(&mut self, v: f32) -> Id {
        let t = self.f32();
        self.unique(OP_CONSTANT, &[t, v.to_bits()])
    }
    pub fn const_bool(&mut self, v: bool) -> Id {
        let t = self.bool();
        self.unique(if v { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, &[t])
    }

    /// A module-scope variable.
    pub fn global(&mut self, class: u32, ty: Id) -> Id {
        let p = self.ptr(class, ty);
        let id = self.id();
        push(&mut self.globals, OP_VARIABLE, &[p, id, class]);
        id
    }

    /// A module-scope variable with a constant initializer.
    pub fn global_init(&mut self, class: u32, ty: Id, init: Id) -> Id {
        let p = self.ptr(class, ty);
        let id = self.id();
        push(&mut self.globals, OP_VARIABLE, &[p, id, class, init]);
        id
    }

    /// A function-scope variable of the function being written.
    pub fn local(&mut self, ty: Id) -> Id {
        let p = self.ptr(SC_FUNCTION, ty);
        let id = self.id();
        push(&mut self.locals, OP_VARIABLE, &[p, id, SC_FUNCTION]);
        id
    }

    /// An instruction with no result.
    pub fn emit(&mut self, op: u16, operands: &[u32]) {
        push(&mut self.code, op, operands);
    }

    /// An instruction with a result of type `ty`.
    pub fn op(&mut self, op: u16, ty: Id, operands: &[u32]) -> Id {
        let id = self.id();
        let mut ops = vec![ty, id];
        ops.extend_from_slice(operands);
        push(&mut self.code, op, &ops);
        id
    }

    pub fn ext(&mut self, ty: Id, inst: u32, args: &[Id]) -> Id {
        let mut ops = vec![self.glsl, inst];
        ops.extend_from_slice(args);
        self.op(OP_EXT_INST, ty, &ops)
    }

    pub fn label(&mut self, id: Id) {
        self.emit(OP_LABEL, &[id]);
    }

    /// The finished module (SPIR-V 1.3), with the function `func` whose first block is
    /// `first`: its variables are moved to the start of that block.
    pub fn finish(self, func_header: Vec<u32>, first: Id) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, self.next, 0];
        words.extend(&self.capabilities);
        words.extend(&self.extensions);
        words.extend(&self.imports);
        push(&mut words, OP_MEMORY_MODEL, &[0, 1]);
        words.extend(&self.entry);
        words.extend(&self.modes);
        words.extend(&self.debug);
        words.extend(&self.annotations);
        words.extend(&self.globals);
        words.extend(&func_header);
        push(&mut words, OP_LABEL, &[first]);
        words.extend(&self.locals);
        // The body starts with the first block's label, already written above.
        words.extend(&self.code[2..]);
        push(&mut words, OP_FUNCTION_END, &[]);
        words
    }

    /// `OpFunction` for `void main()`, written by `finish`.
    pub fn function_header(&mut self, func: Id) -> Vec<u32> {
        let void = self.void();
        let ft = self.func_type(void);
        let mut h = Vec::new();
        push(&mut h, OP_FUNCTION, &[void, func, 0, ft]);
        h
    }
}
