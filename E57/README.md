# E57 — Knowledge-inference sender (held-out elements)

**Status:** FULL RUN COMPLETE 2026-12-11 — verdict FAIL (decisive negative).
Transfer (held-out elements) 0.0% both pairs vs controls ≤1.6%; sanity
(train elements, held-out phrasing) 47.7%, probes 76.6%/40.6%. Packet
carries learned codes, not zero-shot pretrained knowledge. Results:
`runs/E57/e57_full.json`.

Question E56 didn't answer: does the packet carry **pretrained knowledge**,
or only mappings learned from training entities? Statements contain only
element symbols (`Fe`), never names. Adapters train on 8 elements
(H, O, C, N, Fe, Cu, Ag, Au); evaluation includes 8 **held-out elements**
(He, Li, Na, Ca, Zn, Pb, Sn, Hg) whose symbols and names never appear in
adapter training. Transfer success (16-way scoring, chance 6.25%) requires
Qwen2.5's symbol→name knowledge to be transmitted through the packet in a
form the receiver adapter can steer SmolLM2-135M with — despite neither
adapter ever training on those elements.

Arms: sanity (train elements, held-out phrasing/samples) · transfer paired ·
transfer shuffled/random/zero/no-injection · pair-B transfer + wrong-pair.
Pre-registered: KNOWLEDGE TRANSFER if transfer ≥0.40 and ≥ best control
+0.20; PARTIAL if > control+0.10; else FAIL. Sender/receiver config =
E56's proven extraction settings (mean pooling, packet 32, hidden 512,
Stage-A 150 epochs).

```bash
python E57/e57_knowledge.py --smoke --out-dir /tmp/opencode/e57_smoke
python E57/e57_knowledge.py --out-dir runs/E57
```
