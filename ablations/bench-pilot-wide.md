# Kislap bench

checkpoint `latest.pt` | tokenizer `bpe32k` | seed 1337

| task | dataset | items | decontam dropped | metric | value |
|---|---|---:|---:|---|---:|
| own_cloze | own | 200 | 0 | bits/byte | 1.0042 |
| belebele_tgl | facebook/belebele | 900 | 0 | acc | 0.24 (norm 0.2344) |
| belebele_ceb | facebook/belebele | 900 | 0 | acc | 0.2578 (norm 0.2344) |
| nli_fil | - | - | - | UNAVAILABLE | facebook/xnli has no 'fil' config; NewsPH-NLI is loading-script-based (datasets>=3 incompatible); Batayan NLI integration pending |
