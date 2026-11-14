### Table 1. Accuracy (%) on identical questions: Zero-shot vs MDAgents vs Ours.

| Backbone | Dataset | n | Zero-shot | MDAgents | Ours | Ours - MDAgents | p (McNemar) |
|---|---|---|---|---|---|---|---|
| Sarvam-105B | MedQA (En) | 40 | 95.0 | 82.5 | 65.0 | -17.5 | 0.092 |
| Sarvam-105B | MedMCQA (Hi, native) | 40 | 55.0 | -- | 47.5 | -- | -- |
| Sarvam-105B | MedMCQA (Hi, translate-test) | 40 | 60.0 | -- | 47.5 | -- | -- |
| Claude-Haiku-5.5 | MedQA (En) | 150 | 86.7 | 84.0 | 82.7 | -1.3 | 0.804 |
| Claude-Haiku-5.5 | MedMCQA (Hi, native) | 150 | 79.3 | -- | 71.3 | -- | -- |
| Claude-Haiku-5.5 | MedMCQA (Hi, translate-test) | 150 | 74.7 | -- | 71.3 | -- | -- |

### Table 2. Hindi input: native vs translate-test (MedMCQA).

| Backbone | Setup | English | Hindi native | Hindi translate-test | p (native vs TT) |
|---|---|---|---|---|---|
| Sarvam-105B | Zero-shot | -- | 59.3 | 66.0 | 0.132 |
| Sarvam-105B | Ours | -- | -- | 47.5 | -- |
| Claude-Haiku-5.5 | Zero-shot | -- | 79.3 | 74.7 | 0.281 |
| Claude-Haiku-5.5 | Ours | -- | -- | 71.3 | -- |

### Table 3. Effect of the Catfish dissent check (adaptive pipeline).

| Backbone | Dataset | Acc. w/o | Acc. with | Silent % w/o | Silent % with | Fail. attr. % w/o | Fail. attr. % with | Helpful / harmful flips |
|---|---|---|---|---|---|---|---|---|
| Sarvam-105B | MedQA (En) | 82.5 | 65.0 | 20.0 | 8.3 | 0.0 | 16.7 | 2 / 1 |
| Claude-Haiku-5.5 | MedQA (En) | 84.0 | 82.7 | 59.5 | 22.9 | 28.6 | 0.0 | 1 / 2 |

### Table 4. Published results of existing methods (different question sets - context, not head-to-head).

| Method | Backbone | Dataset | Eval set | Acc. | Source |
|---|---|---|---|---|---|
| Zero-shot | GPT-4 | MedQA | 50 Q x 3 seeds | 75.0 | MDAgents, NeurIPS'24, Tab. 2 |
| CoT-SC | GPT-4 | MedQA | 50 Q x 3 seeds | 83.9 | MDAgents, NeurIPS'24, Tab. 2 |
| MedAgents | GPT-4 | MedQA | 50 Q x 3 seeds | 79.1 | MDAgents, NeurIPS'24, Tab. 2 |
| ReConcile | GPT-4 | MedQA | 50 Q x 3 seeds | 81.3 | MDAgents, NeurIPS'24, Tab. 2 |
| MDAgents | GPT-4 | MedQA | 50 Q x 3 seeds | 88.7 | MDAgents, NeurIPS'24, Tab. 2 |
| MDAgents | Gemma-3-4B | MedQA | full test | 39.6 | TeamMedAgents, arXiv'26, Tab. 1 |
| MedAgents | Gemma-3-4B | MedQA | full test | 46.8 | TeamMedAgents, arXiv'26, Tab. 1 |
| TeamMedAgents | Gemma-3-4B | MedQA | full test | 45.5 | TeamMedAgents, arXiv'26, Tab. 1 |
| MDAgents | Gemma-3-4B | MedMCQA | 1,000 Q | 38.5 | TeamMedAgents, arXiv'26, Tab. 1 |
| MedAgents | Gemma-3-4B | MedMCQA | 1,000 Q | 50.8 | TeamMedAgents, arXiv'26, Tab. 1 |
| TeamMedAgents | Gemma-3-4B | MedMCQA | 1,000 Q | 53.3 | TeamMedAgents, arXiv'26, Tab. 1 |
| MDAgents | GPT-4o | MedMCQA | 1,000 Q | 80.8 | TeamMedAgents, arXiv'26, Tab. 1 |
| TeamMedAgents | GPT-4o | MedMCQA | 1,000 Q | 85.4 | TeamMedAgents, arXiv'26, Tab. 1 |
| MDAgents | GPT-4o | MedQA (hard) | MedAgentsBench hard | 36.0 | Catfish, arXiv'25, Tab. 3 |
| Catfish Agent | GPT-4o | MedQA (hard) | MedAgentsBench hard | 50.0 | Catfish, arXiv'25, Tab. 3 |