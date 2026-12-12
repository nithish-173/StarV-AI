from __future__ import annotations
import hashlib, importlib.util, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKFLOW = ROOT / "learning/evaluation/independent_semantic_benchmark_workflow_v1.py"
TARGET = ROOT / "learning/dataset/independent_semantic_benchmark_candidate_v2.jsonl"

PROTECTED = {
"ai_core/semantic_pair_transformer_v7_5.pt":"3C74EFC5C68EC7EEA311716463B90F044A21051EFE5DF6AFA9BDA4EC59DE924E",
"ai_core/semantic_pair_transformer_v7_5_vocabulary.json":"E111AFAC75B38BB810CA4EC9A1D9EFF6C88CB78CED368C1361C3F2F18CB6D49B",
"learning/evaluation/semantic_controlled_factor_benchmark_v7_5.py":"F4039A8B8913330F68972477A5BA39522983EED84B26376B96CF48D93C64A85F",
"learning/dataset/semantic_pair_tokenizer_v7.py":"B37429B7DB4BBE2FEEB130C462697F1178BB984C37B9198DABE8FDCE68B3AAC2",
"learning/dataset/semantic_pairs.jsonl":"1D0A4DCC7CB4C1038C88C574E0D1CEAEB0B1DC433BC6AA5DF317945CD892E5B3",
"learning/dataset/paraphrase_pairs.jsonl":"6108498A489BBC72FFC05CC27B5B478B4E8E0DA159F22CA072636674D7511B00",
"learning/dataset/semantic_targeted_v3_pairs.jsonl":"B660D0C98B00CC5FA98096CCC8F2BCA25D03E05563A94F5F073A9920DED0461C",
"learning/dataset/semantic_positive_augmentation_v7_1.jsonl":"E050CBCB1572512C01EBBBE669BB1B5EB4B6B3E0FF3459621826E76E7CE9441A",
"learning/dataset/semantic_targeted_v7_2_pairs.jsonl":"14A3F994F2F205556BD97693AD6FE8568E44FA8945D09A4353B014C1D659730C",
"learning/dataset/semantic_entity_generalization_v7_4.jsonl":"E9C58A8FE6481AB623FBDC622358DCB90616138B33B668B7B988F55E52403724",
"learning/dataset/semantic_relation_equivalence_v7_5.jsonl":"7AF8DB1EE702B828457E9639F3F4F9E335922E9EEEA31F09F1825F8B317C4DE4",
"learning/dataset/semantic_expansion_v1_approved.jsonl":"3B9C3EBDD9426367314225686C8F7016624483D8FC807DC5D4D5F8CBFD8CF375",
}
FACTORS=("KNOWN_BASELINE","UNSEEN_ENTITY","UNSEEN_RELATION","SEEN_ENTITY_UNSEEN_RELATION","UNSEEN_ENTITY_SEEN_RELATION","BOTH_UNSEEN","REVERSED","DIFFERENT_CONTROL")
SAME={
"CPU":(2,2,2,1,1,1,3,0),"DISPLAY":(1,2,2,2,1,1,3,0),
"RAM":(1,1,2,2,2,1,3,0),"KEYBOARD":(1,1,1,2,2,2,3,0),
"SSD":(2,1,1,1,2,2,3,0),"OS":(2,2,1,1,1,2,3,0)}
DATA={
"CPU":("The CPU","includes","is included in the CPU",[
("a branch predictor","a reorder buffer"),("an instruction decoder","a micro-operation cache"),("an integer execution unit","a floating-point execution unit"),("a load-store unit","a hardware prefetcher"),("a speculative execution unit","a register renaming unit"),("a translation lookaside buffer","a retirement unit"),("a vector processing unit","a cryptographic instruction unit"),("a pipeline scheduler","a dependency checker"),("a level-one instruction cache","a level-one data cache"),("a shared last-level cache","a hardware performance counter"),("a thermal monitoring circuit","a clock control unit"),("a power management controller","a voltage regulation interface"),("a simultaneous multithreading facility","a multicore interconnect"),("an integrated memory controller","a cache coherence controller"),("a debug register set","a machine-check facility"),("a virtualization extension","a secure execution extension"),("a branch target buffer","a return address stack"),("an instruction retirement queue","a physical register file"),("a parity checking circuit","an error correction mechanism"),("a bus interface unit","a direct memory access controller"),("a hardware random number generator","a timestamp counter"),("an on-chip interrupt controller","a system management interface"),("a pre-decode stage","an instruction dispatch stage"),("a floating-point scheduler","a vector register file")]),
"DISPLAY":("The display","supports","is supported by the display",[
("a 120 Hz refresh rate","a 90 Hz refresh rate"),("an IPS panel","an OLED panel"),("a 2560 by 1440 resolution","a 1920 by 1080 resolution"),("ten-point touch input","five-point touch input"),("adaptive brightness","fixed manual brightness"),("HDR video playback","standard dynamic range playback"),("a 16:10 aspect ratio","a 16:9 aspect ratio"),("a matte surface finish","a glossy surface finish"),("wide color gamut output","standard color gamut output"),("hardware blue-light reduction","software-only blue-light reduction"),("portrait orientation","landscape orientation"),("an external display connection","wireless display mirroring"),("variable refresh rate","fixed refresh timing"),("local dimming","global backlight dimming"),("a 500-nit peak brightness","a 300-nit peak brightness"),("a 10-bit color pipeline","an 8-bit color pipeline"),("anti-glare coating","privacy viewing filtering"),("pen input","finger-only touch input"),("automatic rotation","orientation lock"),("frame synchronization","frame duplication"),("edge-to-edge glass","a raised display bezel"),("an always-on information mode","a timed screen-off mode"),("color temperature adjustment","contrast-only adjustment"),("a 4K external output mode","a Full HD external output mode")]),
"RAM":("The RAM module","provides","is provided by the RAM module",[
("8 gigabytes of capacity","16 gigabytes of capacity"),("dual-channel operation","single-channel operation"),("error-correcting code","parity-only checking"),("a 3200 MT/s transfer rate","a 2666 MT/s transfer rate"),("a 64-bit data path","a 32-bit data path"),("volatile data storage","non-volatile data storage"),("a registered memory interface","an unbuffered memory interface"),("a synchronous memory interface","an asynchronous memory interface"),("a 1.2-volt operating profile","a 1.35-volt operating profile"),("rank interleaving","rank-isolated access"),("bank-group access","single-bank access"),("on-die termination","external termination"),("burst data transfers","single-word transfers"),("a refresh cycle controller","a refresh-free storage mode"),("a memory training routine","a fixed timing configuration"),("a thermal sensor","no onboard thermal sensor"),("a soldered package","a removable module package"),("a 16-bank organization","an 8-bank organization"),("a command/address bus","a data-only bus"),("low-power standby states","continuous active operation"),("a memory buffer","a direct controller connection"),("a 1.1-volt low-power profile","a 1.2-volt standard profile"),("write leveling","read leveling"),("a programmable timing table","a fixed timing table")]),
"KEYBOARD":("The keyboard","includes","is included on the keyboard",[
("per-key backlighting","single-zone backlighting"),("a numeric keypad","a compact tenkeyless layout"),("mechanical switches","scissor-switch mechanisms"),("a detachable USB cable","a permanently attached cable"),("programmable macro keys","fixed-function shortcut keys"),("a split ergonomic layout","a straight conventional layout"),("a dedicated media control row","a function-layer media control"),("N-key rollover","six-key rollover"),("a tactile switch response","a linear switch response"),("a low-profile key design","a high-profile key design"),("a spill-resistant construction","an open non-sealed construction"),("a wireless connection","a wired-only connection"),("Bluetooth pairing","USB-only connectivity"),("a palm rest","a palm-rest-free design"),("hot-swappable switches","soldered switches"),("a 1.5-millimeter actuation point","a 2-millimeter actuation point"),("a hardware layout selector","a software-only layout selector"),("a dedicated mute key","a function-layer mute shortcut"),("a metal top plate","a plastic top plate"),("a detachable wrist support","an integrated wrist support"),("a per-key profile memory","a single shared lighting profile"),("an optical switch mechanism","an electrical contact switch"),("a compact 65-percent layout","a full-size layout"),("a rotary volume control","a pair of volume buttons")]),
"SSD":("The SSD","uses","is used by the SSD",[
("TLC NAND flash","QLC NAND flash"),("a PCIe 4.0 interface","a SATA III interface"),("a DRAM cache","a host-memory buffer"),("a five-year warranty","a three-year warranty"),("a 1-terabyte capacity","a 2-terabyte capacity"),("a 7000 MB/s sequential read rate","a 3500 MB/s sequential read rate"),("a dynamic SLC cache","a fixed-size SLC cache"),("hardware encryption","software-only encryption"),("wear-leveling logic","static block mapping"),("garbage collection","host-managed cleanup"),("over-provisioned flash space","fully user-addressable flash space"),("a thermal throttling controller","a fixed-speed controller"),("power-loss protection capacitors","no power-loss protection capacitors"),("a multi-channel flash controller","a single-channel flash controller"),("an M.2 2280 form factor","a 2.5-inch form factor"),("NVMe command queues","AHCI command handling"),("end-to-end data path protection","host-side data checking only"),("a read-only service mode","a standard read-write mode"),("a low-power idle state","continuous active-state operation"),("a firmware health log","a basic status indicator"),("a 4-kilobyte logical sector","a 512-byte logical sector"),("a native command queue","a single outstanding command"),("a controller DRAM buffer","a DRAM-less controller"),("a sustained write cache","a short burst write cache")]),
"OS":("The operating system","supports","is supported by the operating system",[
("multiple user accounts","a single local user account"),("preemptive multitasking","cooperative multitasking"),("virtual memory paging","physical-memory-only execution"),("role-based access control","a single shared permission level"),("journaled file systems","non-journaled file systems"),("process isolation","shared process address spaces"),("kernel modules","a fixed monolithic kernel image"),("automatic security updates","manual security updates"),("encrypted home directories","unencrypted home directories"),("network file sharing","local storage access only"),("container isolation","processes without container isolation"),("hardware device hot-plugging","boot-time-only device discovery"),("system call tracing","application-level logging only"),("scheduled background tasks","foreground tasks only"),("a graphical desktop session","a text-console-only session"),("secure boot verification","legacy unverified boot"),("multiple language locales","a single fixed locale"),("network time synchronization","manual clock setting"),("accessibility input services","standard input services only"),("sandboxed application permissions","unrestricted application permissions"),("a package manager","manual software installation only"),("a swap-space configuration","no swap-space configuration"),("a system event journal","temporary console messages only"),("remote login authentication","local-console authentication only")])}
NOVELTY={
"KNOWN_BASELINE":("KNOWN","KNOWN"),"UNSEEN_ENTITY":("UNSEEN_CONCEPT","KNOWN"),
"UNSEEN_RELATION":("KNOWN","UNSEEN_CONCEPT"),
"SEEN_ENTITY_UNSEEN_RELATION":("KNOWN","UNSEEN_EXPRESSION"),
"UNSEEN_ENTITY_SEEN_RELATION":("UNSEEN_EXPRESSION","KNOWN"),
"BOTH_UNSEEN":("UNSEEN_CONCEPT","UNSEEN_CONCEPT")}

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def verify_hashes():
    bad=[]
    for rel,expected in PROTECTED.items():
        p=ROOT/rel
        if not p.is_file(): bad.append(f"MISSING {rel}"); continue
        actual=digest(p)
        if actual.upper()!=expected.upper(): bad.append(f"MISMATCH {rel}: expected={expected} actual={actual}")
    if bad: raise RuntimeError("Protected-file verification failed:\n"+"\n".join(bad))

def load_workflow():
    spec=importlib.util.spec_from_file_location("benchmark_workflow_v1",WORKFLOW)
    if spec is None or spec.loader is None: raise RuntimeError("Workflow import failed.")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def main():
    print("V2 candidate-only operation; no training, inference, H5/H6, freeze, or checkpoint changes.")
    if TARGET.exists(): raise FileExistsError(f"Refusing to overwrite: {TARGET}")
    verify_hashes(); print("PROTECTED HASHES: PASS (12)")
    if not WORKFLOW.is_file(): raise FileNotFoundError(WORKFLOW)
    w=load_workflow(); vocab=w.load_v7_5_vocabulary()
    print(f"WORKFLOW/VOCABULARY: PASS (v{vocab.get('version')}, {len(vocab.get('token_to_id',{}))} tokens)")
    w.require_explicit_authorization(True,"create V2 candidate file only")

    records=[]; serial=0
    for category in w.BENCHMARK_CATEGORIES:
        subject,verb,passive,items=DATA[category]
        for fi,factor in enumerate(FACTORS):
            for j in range(3):
                serial+=1; first,second=items[fi*3+j]; same=j<SAME[category][fi]
                a=f"{subject} {verb} {first}."
                if factor=="REVERSED": b=f"{first[0].upper()+first[1:]} {passive}."
                elif same:
                    alternatives=(f"{first[0].upper()+first[1:]} {passive}.",
                                  f"{subject} has {first} as one of its supported features.",
                                  f"One supported feature of {subject.lower()} is {first}.")
                    b=alternatives[j]
                else: b=f"{subject} {verb} {second}."
                en,rn=NOVELTY.get(factor,("KNOWN","KNOWN"))
                aa=w.audit_v7_5_vocabulary(a,vocab); ab=w.audit_v7_5_vocabulary(b,vocab)
                total=aa["token_count"]+ab["token_count"]; known=aa["known_token_count"]+ab["known_token_count"]
                vs="IN_VOCABULARY" if known==total else ("OOV" if known==0 else "MIXED")
                records.append({
                    "id":f"ISBCV2-{serial:03d}","record_id":f"ISBCV2-{serial:03d}",
                    "category":category,"factor":factor,"sentence_a":a,"sentence_b":b,
                    "label":1 if same else 0,"entity_novelty":en,"relation_novelty":rn,
                    "vocabulary_status":vs,
                    "novelty_evidence":(
                        f"ENTITY EVIDENCE: Candidate entity/concept for review: {first}. "
                        "Provisional drafting note only; compare with the full source corpus and domain knowledge.\n"
                        f"RELATION EVIDENCE: Candidate relation for review: {verb} {first}. "
                        "Provisional drafting note only; an independent reviewer must assess novelty and label correctness."
                    ),
                    "provenance":"INDEPENDENTLY_AUTHORED","author_id":"AI_ASSISTED_DRAFT",
                    "authoring_note":(
                        "Newly composed for V2; not intentionally copied from source records. "
                        "Authoring was not blind to the source-corpus inventory. This does not "
                        "establish semantic independence or novelty; independent human review is required."
                    ),
                    "reviewer_id":"","review_timestamp":"","review_status":"PENDING",
                    "review_evidence":"","review_rationale":"","review_confidence":"",
                    "review_limitations":"","review_notes":"","revision_history":[]
                })
    if len(records)!=144: raise RuntimeError(f"Expected 144 records, got {len(records)}")
    h2=w.validate_h2_allocation(records)
    h3=w.validate_h3_review_records(records,require_all_approved=False)
    h4=w.validate_h4_novelty_vocabulary(records,vocabulary=vocab)
    print("H2:", "PASS" if h2["passed"] else "FAIL",h2.get("label_counts"))
    print("H3:", "PASS" if h3["passed"] else "FAIL",h3.get("status_counts"))
    print("H4:", "PASS" if h4["passed"] else "FAIL",
          "sources",h4.get("source_dataset_count"),h4.get("source_record_count"),
          "lexical matches",h4.get("source_evidence_match_count"))
    problems=[]
    for name,result in (("H2",h2),("H3",h3),("H4",h4)):
        if not result["passed"]: problems += [f"{name}: {x}" for x in result.get("errors",[])]
    if problems: raise RuntimeError("Validation failed; candidate NOT written:\n"+"\n".join(problems[:80]))
    if h3.get("status_counts")!={"PENDING":144}: raise RuntimeError("Expected all 144 reviews PENDING.")
    payload="".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in records)
    verify_hashes()
    TARGET.parent.mkdir(parents=True,exist_ok=True)
    with TARGET.open("x",encoding="utf-8",newline="\n") as f: f.write(payload)
    verify_hashes()
    print("\nCREATED:",TARGET.relative_to(ROOT).as_posix())
    print("RECORDS:",len(records),"LABELS:",dict(Counter("SAME" if r["label"]==1 else "DIFFERENT" for r in records)))
    print("REVIEWS:",dict(Counter(r["review_status"] for r in records)))
    print("VOCABULARY:",dict(Counter(r["vocabulary_status"] for r in records)))
    print("SHA256:",digest(TARGET))
    print("PROTECTED HASHES AFTER WRITE: PASS")
    print("All records remain draft candidates; human review is mandatory.")

if __name__=="__main__":
    try: main()
    except Exception as e:
        print(f"STOPPED SAFELY: {e}",file=sys.stderr); sys.exit(1)
