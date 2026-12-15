use gir::{Builder, Function, Loc, SyncPolicy, Term, Ty};
use llvm::{ModuleMeta, emit_module};
use std::collections::BTreeSet;

fn meta(sync: SyncPolicy) -> ModuleMeta {
    ModuleMeta {
        entry: 0x1000,
        image_path: String::new(),
        miss_log: String::new(),
        sync,
        platform_config: Vec::new(),
        hooks: Default::default(),
    }
}

fn caller(addr: u64) -> Function {
    let mut f = Function::new(addr, "caller");
    f.add_block(addr);
    let mut b = Builder::new(f);
    let arg = b.get(Loc::X(0));
    let one = b.konst(Ty::I64, 1);
    let next = b.add(arg, one);
    b.set(Loc::X(0), next);
    b.set(Loc::X(1), next);
    let saved = b.get(Loc::X(0));
    b.set(Loc::X(19), saved);
    let target = b.get(Loc::X(1));
    b.call_indirect(target, addr + 4);
    let returned = b.get(Loc::X(0));
    b.set(Loc::X(19), returned);
    let flag = b.konst(Ty::I1, 1);
    b.set(Loc::Z, flag);
    let lr = b.get(Loc::X(30));
    b.terminate(Term::Ret(lr));
    b.finish()
}

fn block0(text: &str, addr: u64) -> &str {
    let marker = format!("define hidden void @f_{addr:x}");
    let start = text.find(&marker).unwrap_or_else(|| panic!("missing function {addr:#x}"));
    let body_end = text[start..].find("\n}\n").expect("unterminated function") + start;
    let body = &text[start..body_end];
    body.split("b0:").nth(1).expect("missing entry block")
}

fn around_call(text: &str, addr: u64) -> (&str, &str, &str) {
    let block = block0(text, addr);
    let (before_lookup, after_lookup) = block.split_once("@rt_lookup(ptr %c").expect("no lookup");
    let call_offset = after_lookup.find("call void %").expect("no indirect call");
    let after_call = &after_lookup[call_offset + "call void %".len()..];
    let check_offset = after_call.find("icmp eq i64").expect("no return-address check");
    let (call_to_check, after_check) = after_call.split_at(check_offset);
    let (check_and_unwind, return_path) = after_check.split_once("\nrk").expect("no matched-return block");
    assert!(check_and_unwind.contains("ret void"), "a mismatched return address unwinds");
    assert!(!check_and_unwind.contains("ptr %p.x0"), "unwinding must not reload caller state");
    (before_lookup, call_to_check, return_path)
}

#[test]
fn indirect_call_syncs_all_state_after_return_check() {
    let text = emit_module(&[caller(0x1000)], &meta(SyncPolicy::default()));
    let (before, call_to_check, return_path) = around_call(&text, 0x1000);
    for loc in ["x0", "x1", "x19", "zf"] {
        assert!(before.contains(&format!("ptr %p.{loc}")), "indirect call must spill {loc}");
    }
    assert!(!call_to_check.contains("ptr %p."), "state reload must wait for the return-address check");
    assert!(return_path.contains("load i64, ptr %p.x0"), "return path reloads x0");
    assert!(return_path.contains("load i64, ptr %p.x1"), "return path reloads x1");
    assert!(return_path.contains("load i64, ptr %p.x19"), "return path reloads x19");
    assert!(return_path.contains("load i8, ptr %p.zf"), "return path reloads the flags");
}

#[test]
fn abi_sync_keeps_preserved_state_live_after_spilling_it_for_the_call() {
    let skipped: BTreeSet<Loc> = [Loc::X(19), Loc::Z].into_iter().collect();
    let policy =
        SyncPolicy { call_unread: skipped.clone(), call_kept: skipped, ret_dead: [Loc::Z].into_iter().collect() };
    let text = emit_module(&[caller(0x1000)], &meta(policy));
    let (before, call_to_check, return_path) = around_call(&text, 0x1000);
    assert!(before.contains("ptr %p.x0"), "arguments are still written");
    assert!(before.contains("ptr %p.x1"), "the indirect target is still written");
    assert!(!before.contains("ptr %p.x19"), "the policy skips x19 before the call");
    assert!(!before.contains("ptr %p.zf"), "the policy skips flags before the call");
    assert!(!call_to_check.contains("ptr %p."), "state reload must wait for the return-address check");
    assert!(return_path.contains("load i64, ptr %p.x0"), "x0 is reloaded");
    assert!(return_path.contains("load i64, ptr %p.x1"), "x1 is reloaded");
    assert!(!return_path.contains("load i64, ptr %p.x19"), "x19 stays live in SSA");
    assert!(!return_path.contains("load i8, ptr %p.zf"), "flags are not reloaded");
    assert!(return_path.contains("ptr %p.x19"), "the preserved register is still written at return");
    assert!(!return_path.contains("ptr %p.zf"), "dead flags are not written at return");
}

#[test]
fn tail_indirect_and_switch_fallback_fully_sync_before_lookup() {
    let mut tail = Function::new(0x1000, "tail");
    tail.add_block(0x1000);
    let mut b = Builder::new(tail);
    let x0 = b.get(Loc::X(0));
    b.set(Loc::X(19), x0);
    let flag = b.konst(Ty::I1, 1);
    b.set(Loc::Z, flag);
    let target = b.get(Loc::X(1));
    b.terminate(Term::TailIndirect(target));
    let tail = b.finish();

    let text = emit_module(&[tail], &meta(SyncPolicy::default()));
    let block = block0(&text, 0x1000);
    let lookup = block.find("@rt_lookup(ptr %c").expect("tail indirect lookup");
    let before = &block[..lookup];
    assert!(before.contains("ptr %p.x0") && before.contains("ptr %p.x19") && before.contains("ptr %p.zf"));
    assert!(block[lookup..].contains("musttail call void %"));

    let mut switch = Function::new(0x2000, "switch");
    switch.add_block(0x2000);
    let known = switch.add_block(0x2008);
    let mut b = Builder::new(switch);
    let x0 = b.get(Loc::X(0));
    b.set(Loc::X(19), x0);
    let flag = b.konst(Ty::I1, 1);
    b.set(Loc::Z, flag);
    let key = b.get(Loc::X(1));
    b.terminate(Term::Switch(key, vec![(0x2008, known)]));
    b.switch_to(known);
    let lr = b.get(Loc::X(30));
    b.terminate(Term::Ret(lr));
    let switch = b.finish();

    let text = emit_module(&[switch], &meta(SyncPolicy::default()));
    let block = block0(&text, 0x2000);
    let lookup = block.find("@rt_lookup(ptr %c").expect("switch fallback lookup");
    let before = &block[..lookup];
    assert!(before.contains("ptr %p.x0") && before.contains("ptr %p.x19") && before.contains("ptr %p.zf"));
}
