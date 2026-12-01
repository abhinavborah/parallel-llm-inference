# Figures

PlantUML sources and their rendered output, used by the final report and the slides.

| Source | Shows | Rendered |
|---|---|---|
| `architecture.puml` | The two laptops: gateway and Stage 1 on Host A (macOS), Stage 0 on Host B (Windows), the supervisors, the gRPC links and the heartbeat streams | `architecture.pdf`, `architecture.png` |
| `decode_sequence.puml` | One request: prefill and decode steps across the gateway, Stage 0 and Stage 1, with request id, attempt and step | `decode_sequence.pdf`, `decode_sequence.png` |
| `recovery_sequence_slide.puml` | Shorter version of the recovery sequence for the slides | `recovery_sequence_slide.pdf`, `recovery_sequence_slide.png` |
| `recovery_sequence.puml` | A stage dies, detection, epoch bump, respawn, registration, replay, and a late output of the old epoch dropped as stale | `recovery_sequence.pdf`, `recovery_sequence.png` |

Render all figures from this folder:

```
plantuml -tpdf *.puml
plantuml -tpng *.puml
```
