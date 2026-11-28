# Numerical & Semantic Accuracy Evaluation: PyTorch FP32 / BF16 (GPU Baseline) vs. KR260 INT8 Hardware Accelerator (20 WAV Queries)

* **Target Hardware Platform:** Xilinx Kria KR260 Robotics Starter Kit (`XCK26-SFVC784-2LV-C`) — `16×16` Output-Stationary INT8 GEMM Accelerator @ **200 MHz** (`Mode 2: PS + PL`)
* **Golden Reference Platform:** NVIDIA GPU running Hugging Face `Qwen2AudioForConditionalGeneration` in **FP32 (`torch.float32`)** and **BF16 (`torch.bfloat16`)**
* **Model:** `tranquangchung/qwen2-audio-dialogue` (32-layer Whisper-large Audio Encoder + Audio Projector + 24-layer Qwen2-0.5B LLM)
* **Quantization Scheme:** **INT8 P1.5** (SmoothQuant + Symmetric Per-Channel INT8 Weights + Static INT8 Activations `margin = 1.5` + 3-Digit Base-128 INT8 Outlier Fallback `c = 2.0`)
* **Dataset:** **20 `.wav` files** (`16 kHz`, mono) — 14 in-domain queries (`01.wav`–`14.wav`) + 6 unseen Out-of-Distribution (OOD) queries (`15_voiceassistant.wav`–`20_alpacaaudio.wav`)

---

## 1. Aggregate Accuracy & Semantic Similarity Summary

| Evaluation Metric | All 20 WAVs (`01`–`20`) | Original 14 WAVs (`01`–`14`) | Unseen 6 OOD WAVs (`15`–`20`) | Reference / Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Teacher-Forced Tokens Evaluated** | `1,428` tokens | `1,002` tokens | `426` tokens | Full generated token trajectories |
| **Teacher-Forced Top-1 Agreement (`INT8` vs. `FP32`)** | **`90.69%`** (`1,295 / 1,428`) | **`89.32%`** (`895 / 1,002`) | **`93.90%`** (`400 / 426`) | Consistent with 50-clip calibration (`91.96%`) |
| **Teacher-Forced Top-5 Agreement (`INT8` vs. `FP32`)** | **`99.79%`** | **`99.70%`** | **`100.00%`** (`426 / 426`) | **17/20 files (and 6/6 OOD files) achieve 100.00% Top-5** |
| **Semantic Cosine Similarity (`KR260 INT8` vs. `FP32`)** | **`83.98%`** | **`80.73%`** | **`91.57%`** | Evaluated with `sentence-transformers/all-MiniLM-L6-v2` |
| **Semantic Cosine Similarity (`BF16` vs. `FP32` Ref)** | `94.75%` | `93.97%` | `96.56%` | GPU `BF16` vs. GPU `FP32` reference |
| **ROUGE-L F1 (`KR260 INT8` vs. `FP32`)** | `52.03%` | `47.07%` | **`63.58%`** | Free-running autoregressive text overlap |
| **Word Similarity (`KR260 INT8` vs. `FP32`)** | `49.57%` | `44.05%` | **`62.45%`** | `100.0%` exact match on factual query `11.wav` |
| **KR260 Hardware Bit-True Match (`PS+PL` vs. `100% PS`)** | **`100.00%`** (`0.00%` WER) | **`100.00%`** (`0.00%` WER) | **`100.00%`** (`0.00%` WER) | Zero hardware-induced deviation across `1,451` tokens |
| **KR260 End-to-End Speedup (`PS+PL` vs. `100% PS`)** | **`12.47x` faster** | **`13.17x` faster** | **`10.45x` faster** | `6,432.46 s` reduced to `515.92 s` (`25.80 s/wav`) |

---

## 2. Quantitative Comparison Table (`PyTorch FP32` vs. `BF16` vs. `KR260 INT8`)

```text
======================================================================================================================================================
QUANTITATIVE COMPARISON TABLE: PYTORCH FP32 vs. BF16 vs. KR260 INT8 (PS + PL) ACROSS 20 WAV FILES
======================================================================================================================================================
WAV                    | Group            | FP32/INT8 Tok |  TF Top1  TF Top5 |  INT8 SemCos  ROUGE-L  WordSim |  BF16 SemCos  ROUGE-L | KR260 Speedup
------------------------------------------------------------------------------------------------------------------------------------------------------
01.wav                 | Original (01-14) |       91 / 86 |   87.06%  100.00% |       77.88%   50.00%   41.33% |       78.66%   46.06% |        12.54x
02.wav                 | Original (01-14) |       90 / 98 |   93.81%  100.00% |       95.23%   68.71%   68.32% |       93.58%   63.09% |        12.12x
03.wav                 | Original (01-14) |       85 / 64 |   93.65%  100.00% |       43.50%   43.94%   41.27% |      100.00%  100.00% |        12.14x
04.wav                 | Original (01-14) |      100 / 69 |   89.71%  100.00% |       76.57%   25.85%   25.35% |      100.00%  100.00% |        13.24x
05.wav                 | Original (01-14) |       57 / 63 |   95.16%  100.00% |       91.18%   40.00%   39.22% |       95.22%   71.15% |        12.07x
06.wav                 | Original (01-14) |      99 / 134 |   88.64%   99.24% |       94.19%   44.22%   40.61% |       95.75%   71.86% |        10.08x
07.wav                 | Original (01-14) |       77 / 67 |   90.91%  100.00% |       89.13%   30.00%   28.57% |       97.31%   86.96% |        14.81x
08.wav                 | Original (01-14) |       74 / 76 |   89.33%   98.67% |       94.47%   45.31%   39.68% |       88.11%   51.57% |        13.46x
09.wav                 | Original (01-14) |       62 / 75 |   93.24%  100.00% |       89.44%   35.59%   33.90% |       94.77%   61.79% |        12.43x
10.wav                 | Original (01-14) |      112 / 96 |   86.32%  100.00% |       95.79%   46.86%   45.09% |       76.29%   25.29% |        12.05x
11.wav                 | Original (01-14) |       10 / 10 |  100.00%  100.00% |      100.00%  100.00%  100.00% |      100.00%  100.00% |        20.85x
12.wav                 | Original (01-14) |       38 / 59 |   84.48%  100.00% |       48.31%   41.56%   37.84% |      100.00%  100.00% |        15.79x
13.wav                 | Original (01-14) |       24 / 25 |   75.00%  100.00% |       81.63%   64.29%   57.14% |      100.00%  100.00% |        18.37x
14.wav                 | Original (01-14) |       82 / 97 |   85.11%   98.94% |       52.84%   22.70%   18.44% |       95.95%   63.57% |        13.55x
15_voiceassistant.wav  | OOD New (15-20)  |       57 / 62 |   96.72%  100.00% |       99.29%   91.43%   91.26% |       96.67%   88.66% |        10.29x
16_voiceassistant.wav  | OOD New (15-20)  |       46 / 46 |   95.56%  100.00% |       89.39%   60.00%   56.41% |       99.98%   97.50% |        12.74x
17_voiceassistant.wav  | OOD New (15-20)  |       46 / 46 |   97.78%  100.00% |       96.53%   97.50%   97.37% |      100.00%  100.00% |        12.23x
18_alpacaaudio.wav     | OOD New (15-20)  |     158 / 127 |   93.65%  100.00% |       87.25%   30.09%   26.79% |       83.29%   29.96% |         7.31x
19_alpacaaudio.wav     | OOD New (15-20)  |     122 / 117 |   93.97%  100.00% |       97.17%   75.36%   75.73% |       99.61%   96.26% |         8.43x
20_alpacaaudio.wav     | OOD New (15-20)  |       36 / 34 |   81.82%  100.00% |       79.77%   27.12%   27.12% |       99.84%   92.54% |        16.73x
------------------------------------------------------------------------------------------------------------------------------------------------------

========================================================================================================================
GROUP SUMMARY: ALL 20 WAVs (01-20) (n=20 WAVs, 1428 teacher-forced tokens)
========================================================================================================================
  Teacher-Forced Top-1 Token Agreement (INT8 vs FP32) :  90.69% (1295/1428 tokens)
  Teacher-Forced Top-5 Token Agreement (INT8 vs FP32) :  99.79%
  Avg Semantic Cosine Similarity (KR260 INT8 vs FP32) :  83.98%  (BF16 vs FP32: 94.75%)
  Avg ROUGE-L F1 Score           (KR260 INT8 vs FP32) :  52.03%  (BF16 vs FP32: 77.31%)
  Avg Word Similarity            (KR260 INT8 vs FP32) :  49.57%  (BF16 vs FP32: 76.24%)

========================================================================================================================
GROUP SUMMARY: ORIGINAL 14 WAVs (01-14) (n=14 WAVs, 1002 teacher-forced tokens)
========================================================================================================================
  Teacher-Forced Top-1 Token Agreement (INT8 vs FP32) :  89.32% (895/1002 tokens)
  Teacher-Forced Top-5 Token Agreement (INT8 vs FP32) :  99.70%
  Avg Semantic Cosine Similarity (KR260 INT8 vs FP32) :  80.73%  (BF16 vs FP32: 93.97%)
  Avg ROUGE-L F1 Score           (KR260 INT8 vs FP32) :  47.07%  (BF16 vs FP32: 74.38%)
  Avg Word Similarity            (KR260 INT8 vs FP32) :  44.05%  (BF16 vs FP32: 73.34%)

========================================================================================================================
GROUP SUMMARY: NEW 6 OOD WAVs (15-20) (n=6 WAVs, 426 teacher-forced tokens)
========================================================================================================================
  Teacher-Forced Top-1 Token Agreement (INT8 vs FP32) :  93.90% (400/426 tokens)
  Teacher-Forced Top-5 Token Agreement (INT8 vs FP32) : 100.00%
  Avg Semantic Cosine Similarity (KR260 INT8 vs FP32) :  91.57%  (BF16 vs FP32: 96.56%)
  Avg ROUGE-L F1 Score           (KR260 INT8 vs FP32) :  63.58%  (BF16 vs FP32: 84.15%)
  Avg Word Similarity            (KR260 INT8 vs FP32) :  62.45%  (BF16 vs FP32: 83.00%)
```

---

## 3. Per-WAV Qualitative & Semantic Comparison (`PyTorch FP32` vs. `KR260 INT8`)

```text
====================================================================================================
PER-WAV QUALITATIVE & SEMANTIC COMPARISON: PYTORCH FP32 (GPU) vs. KR260 INT8 (PS + PL)
====================================================================================================
-----
WAV               : 01.wav [Original (01-14)]
Question          : If you had to live in a video game universe for a year, which one would you choose?
Answer (FP32 GPU) : That's an interesting question! Personally, I think the universe would be incredibly peaceful if it were a good old-fashioned video game world. There wouldn't be any conflict or violence between players. On the other hand, some people might find that a more realistic or fair scenario could have more consequences. It really depends on what kind of balance you're looking for in such a setting. What about you? Which universe do you imagine being the most balanced?
Answer (KR260 PL) : That's an interesting question! Personally, I think the universe would be a very peaceful one. It wouldn't have as much conflict or violence as some other universes might have. On the other hand, if it were a chaotic universe with lots of different worlds and possibilities, that could make for a more exciting adventure. Ultimately, it depends on what kind of experiences you're looking to have while living in such a universe.
Metrics           : TF Top-1: 87.1% | TF Top-5: 100.0% | SemCos: 77.9% | ROUGE-L: 50.0% | WordSim: 41.3%
-----
WAV               : 02.wav [Original (01-14)]
Question          : Would you rather be able to speak every language fluently or play every musical instrument perfectly?
Answer (FP32 GPU) : That's an interesting question! Personally, I think it would be fun to have the ability to speak every language fluently, as that could make travel even more exciting. On the other hand, playing all musical instruments perfectly might allow me to create such diverse and rich experiences for people around me. Both options offer unique ways of connecting with others, but they also require different skills and interests. What about you? Which option appeals to you more?
Answer (KR260 PL) : That's an interesting question! Personally, I think it would be more enjoyable to have the ability to speak every language fluently. It could make travel even more exciting because you can immerse yourself fully in each culture. On the other hand, playing all musical instruments perfectly might bring out a deeper appreciation for music and its diverse forms of expression. Both options offer unique experiences, but they also require different levels of dedication and passion. What about you? Which option appeals to you more?
Metrics           : TF Top-1: 93.8% | TF Top-5: 100.0% | SemCos: 95.2% | ROUGE-L: 68.7% | WordSim: 68.3%
-----
WAV               : 03.wav [Original (01-14)]
Question          : If animals could talk, which species do you think would be the rudest?
Answer (FP32 GPU) : It's important to remember that animals communicate differently from humans, so it's not appropriate or ethical to label any species as rude. Each animal has its own unique way of expressing itself, and their behavior is shaped by their environment and experiences. Instead of labeling, I encourage understanding and compassion towards all living beings. If you have concerns about animal behavior, consider consulting with a professional who can provide guidance based on scientific knowledge.
Answer (KR260 PL) : It's important to remember that animals communicate differently from humans, so it wouldn't make sense to say one species is the "ruakest." Each animal has its own unique way of expressing itself. If you're curious about how different species might interact with each other or themselves, I'd be happy to help explain!
Metrics           : TF Top-1: 93.7% | TF Top-5: 100.0% | SemCos: 43.5% | ROUGE-L: 43.9% | WordSim: 41.3%
-----
WAV               : 04.wav [Original (01-14)]
Question          : If you found a suitcase with $1 million inside but no ID, would you keep it or turn it in?
Answer (FP32 GPU) : If you found a suitcase with $1,000 inside but no ID, it's generally best to keep the contents as they are. The suitcase is likely filled with important documents, valuables, or personal items that could be valuable if needed later. Keeping it might void your insurance policy, which could cover lost or stolen goods. It’s also wise to check for any legal requirements or restrictions on keeping such shipments. If you're unsure, consulting with an insurance professional would provide clarity.
Answer (KR260 PL) : It's important to consider the ethical implications of keeping or turning someone else's property without permission. If you find a suitcase with money inside but no ID, it might be best to keep it. Doing so could be considered theft and is illegal. It’s always better to respect other people's belongings and seek legal ways to resolve any issues.
Metrics           : TF Top-1: 89.7% | TF Top-5: 100.0% | SemCos: 76.6% | ROUGE-L: 25.9% | WordSim: 25.4%
-----
WAV               : 05.wav [Original (01-14)]
Question          : If you were a ghost, who would you haunt and how?
Answer (FP32 GPU) : If I were a ghost, I would hunt someone who has been causing me distress or negativity. This could be a close friend, family member, or even an antagonist that's been taking advantage of you. The goal would be to protect yourself from their negative impact on your life.
Answer (KR260 PL) : If I were a ghost, I would hunt someone who has been causing me distress or negativity. It's important to surround yourself with positive influences and those who uplift you. Harming others won't make things better for them, but finding ways to protect and support each other can create a more harmonious world.
Metrics           : TF Top-1: 95.2% | TF Top-5: 100.0% | SemCos: 91.2% | ROUGE-L: 40.0% | WordSim: 39.2%
-----
WAV               : 06.wav [Original (01-14)]
Question          : Would you rather travel 100 years into the past or 100 years into the future?
Answer (FP32 GPU) : That's an interesting question! Personally, I think traveling 100 years into the past would be fascinating because it allows me to experience life with more context and detail. On the other hand, traveling 100 years into the future might blur the lines of reality for me, making it hard for me to imagine or feel those experiences. It really depends on what kind of memories and perspectives you value most. What about you? Do you prefer traveling through time or time travel?
Answer (KR260 PL) : That's an interesting question! Personally, I think traveling 100 years into the past would be more exciting because it would allow me to witness some of the most significant changes that have occurred over those millennia. On the other hand, traveling 100 years into the future might feel overwhelming due to the vast distance between now and then. It could be fascinating to imagine how life might evolve or what new technologies and discoveries might emerge from such a journey. Ultimately, it comes down to personal preference: traveling through time can be thrilling for those who enjoy experiencing historical events, while traveling back in time offers a sense of adventure with possibilities that seem limitless.
Metrics           : TF Top-1: 88.6% | TF Top-5: 99.2% | SemCos: 94.2% | ROUGE-L: 44.2% | WordSim: 40.6%
-----
WAV               : 07.wav [Original (01-14)]
Question          : If you could only eat one cuisine (Italian, Japanese, Mexican, etc.) for the rest of your life, what would it be?
Answer (FP32 GPU) : If I could only eat one cuisine for the rest of my life, Italian would be my top choice. The rich flavors, impeccable cooking techniques, and vibrant culture make it an unforgettable experience to try authentic dishes like spaghetti carbonara or gelato. Plus, the warm hospitality that accompanies each meal adds another layer of joy and comfort. What about you? Which cuisine would you choose?
Answer (KR260 PL) : That's such an interesting question! If I could choose one cuisine to eat, it would be Italian. It has so many delicious options like pasta, pizza, and various types of seafood. Plus, the flavors can vary from mild to intense, making each bite unique. What about you? Which cuisine do you enjoy the most?
Metrics           : TF Top-1: 90.9% | TF Top-5: 100.0% | SemCos: 89.1% | ROUGE-L: 30.0% | WordSim: 28.6%
-----
WAV               : 08.wav [Original (01-14)]
Question          : If you were forced to participate in the Olympics, which sport would you have the best chance of not embarrassing yourself in?
Answer (FP32 GPU) : If you were forced to participate in the Olympic Games, I would choose to participate in swimming. Swimming is an incredibly challenging sport that requires endurance, skill, and precision. The pressure on your body during a race can be intense, but it's also exhilarating because of the mental challenge involved. Plus, swimming offers a variety of challenges and opportunities for personal growth.
Answer (KR260 PL) : If you were forced to participate in the Olympic Games, I would choose to participate in swimming. Swimming is an exhilarating event with fast-paced races, competitive paddles, and the sense of accomplishment that comes from crossing borders. It's also a sport where you can meet new friends and learn valuable skills. Plus, it’s a great way to challenge yourself physically and mentally.
Metrics           : TF Top-1: 89.3% | TF Top-5: 98.7% | SemCos: 94.5% | ROUGE-L: 45.3% | WordSim: 39.7%
-----
WAV               : 09.wav [Original (01-14)]
Question          : If you could cure one disease or solve one world problem, which would you pick?
Answer (FP32 GPU) : If I could choose one disease or problem to cure or solve, I would pick the most widespread and potentially transformative issue globally, such as climate change. Addressing this problem requires collective global effort, sustainable practices, and collaborative international cooperation, which can lead to significant positive changes for our planet and future generations.
Answer (KR260 PL) : If I could choose one disease or problem to cure or solve, I would pick global health crises like pandemics. Pandemics require immediate attention due to the vast number of people affected, the potential for widespread transmission, and the need for coordinated international efforts to control the spread of diseases. Addressing such issues would not only save lives but also help rebuild societies and economies.
Metrics           : TF Top-1: 93.2% | TF Top-5: 100.0% | SemCos: 89.4% | ROUGE-L: 35.6% | WordSim: 33.9%
-----
WAV               : 10.wav [Original (01-14)]
Question          : If you had to delete all apps from your phone except for three, which ones would you keep?
Answer (FP32 GPU) : If you need to delete all apps from your phone except for three, you would typically go into the app store or settings menu of your phone. Look for an option related to "Applications" or "Applications installed." Once there, select the specific apps you want to remove. If you're using a smartphone with iOS, you can usually do this through Settings > Security > Apps & Data. For Android phones, it might be under "Developer options" or similar sections. Always ensure that you have backed up any important data before proceeding with the deletion process.
Answer (KR260 PL) : If you want to delete all apps from your phone except for three, you would need to access the app management section of your phone. Look for an option related to "Applications" or "installed apps." Then, find the list of installed apps and select the ones you do not want to remove. This way, only those specific apps will be deleted. If you're using a specific app store like Google Play Store, make sure to follow their guidelines for uninstalling apps.
Metrics           : TF Top-1: 86.3% | TF Top-5: 100.0% | SemCos: 95.8% | ROUGE-L: 46.9% | WordSim: 45.1%
-----
WAV               : 11.wav [Original (01-14)]
Question          : What is the capital city of Vietnam?
Answer (FP32 GPU) : The capital city of Vietnam is Hanoi.
Answer (KR260 PL) : The capital city of Vietnam is Hanoi.
Metrics           : TF Top-1: 100.0% | TF Top-5: 100.0% | SemCos: 100.0% | ROUGE-L: 100.0% | WordSim: 100.0%
-----
WAV               : 12.wav [Original (01-14)]
Question          : Vietnam is consistently one of the world's top two exporters of which caffeinated commodity?
Answer (FP32 GPU) : Biotin is indeed one of the world's top two exports of vitamin B12. It has been used for centuries as a supplement to support brain health and overall well-being.
Answer (KR260 PL) : Bioturnum is indeed one of the world's top two exports of cinnamant. It's commonly used as a flavoring for various products like candies, baked goods, and even some types of beverages. Its versatility and affordability make it a significant part of global culinary choices.
Metrics           : TF Top-1: 84.5% | TF Top-5: 100.0% | SemCos: 48.3% | ROUGE-L: 41.6% | WordSim: 37.8%
-----
WAV               : 13.wav [Original (01-14)]
Question          : What is the ancient name of Hanoi, which translates to Ascending Dragon?
Answer (FP32 GPU) : The ancient name for Hnepi is "Hinupi," which translates to "the rising dragon."
Answer (KR260 PL) : The ancient name of Hnepi is Haeno, which translates to 'acending dragon' in modern English.
Metrics           : TF Top-1: 75.0% | TF Top-5: 100.0% | SemCos: 81.6% | ROUGE-L: 64.3% | WordSim: 57.1%
-----
WAV               : 14.wav [Original (01-14)]
Question          : In Vietnamese culture, what are the specific flowers used to decorate homes during the Tet holiday (Lunar New Year) in the North versus the South?
Answer (FP32 GPU) : In Vietnamese culture, the specific flowers used to decorate homes during the Tet-up holiday are called "Bánh Mì." These vibrant flowers symbolize purity, fertility, and new life. They are often displayed on front doors or placed around the house as decorations. The Bánh Mì flowers also represent the spirits of deceased family members, which is why they are so meaningful and cherished during this special time.
Answer (KR260 PL) : During the Citadel Holiday Lunar New Year in the North, you commonly use traditional flowers like peonies, lilies, and dahlias to decorate homes. Peonies symbolize prosperity and good luck, while lilies represent purity and new beginnings. Dahlias, often referred to as "balloon flowers," are also popular for their bright colors and floral designs. These flowers are chosen because they have strong fragrances that can enhance the festive atmosphere of the holiday season.
Metrics           : TF Top-1: 85.1% | TF Top-5: 98.9% | SemCos: 52.8% | ROUGE-L: 22.7% | WordSim: 18.4%
-----
WAV               : 15_voiceassistant.wav [OOD New (15-20)]
Question          : What makes you different from other assistant models?
Answer (FP32 GPU) : Hello! I'm Omni, and what sets me apart is my ability to provide real-time assistance across various tasks, from answering questions to offering complex solutions. My training on advanced GPU clusters enhances my reasoning and audio-based inference capabilities, making me more effective than many other AI models.
Answer (KR260 PL) : Hello! I'm Omni, and what sets me apart is my ability to provide real-time assistance across various tasks, from answering questions to offering advice tailored to your needs. My training on advanced GPU clusters enhances my reasoning and audio-based inference capabilities, making me more efficient and effective than many other AI models.
Metrics           : TF Top-1: 96.7% | TF Top-5: 100.0% | SemCos: 99.3% | ROUGE-L: 91.4% | WordSim: 91.3%
-----
WAV               : 16_voiceassistant.wav [OOD New (15-20)]
Question          : Can you share a brief summary of your existence?
Answer (FP32 GPU) : Hello! My name is Omni, and I am an AI voice assistant designed to assist with various tasks like answering questions and providing advice. I'm here to help you in real time, so feel free to ask me anything!
Answer (KR260 PL) : Hello! My name is Omni, and I'm an AI voice assistant designed to help with various tasks like answering questions and providing advice. I operate using advanced algorithms and powerful computing resources, enabling me to understand and respond effectively.
Metrics           : TF Top-1: 95.6% | TF Top-5: 100.0% | SemCos: 89.4% | ROUGE-L: 60.0% | WordSim: 56.4%
-----
WAV               : 17_voiceassistant.wav [OOD New (15-20)]
Question          : Can you give me an introduction of yourself?
Answer (FP32 GPU) : Hello! My name is Omni, and I'm an AI voice assistant designed to help with various tasks like answering questions and offering advice. I'm here to assist you in real time, so feel free to ask me anything!
Answer (KR260 PL) : Hello! My name is Omni, and I'm an advanced voice assistant designed to help with various tasks like answering questions and offering advice. I'm here to assist you in real time, so feel free to ask me anything!
Metrics           : TF Top-1: 97.8% | TF Top-5: 100.0% | SemCos: 96.5% | ROUGE-L: 97.5% | WordSim: 97.4%
-----
WAV               : 18_alpacaaudio.wav [OOD New (15-20)]
Question          : Tell me about the movie Star Wars.
Answer (FP32 GPU) : "Star Wars," released in 1977, is the original film in the Star Wars series starring Harrison Ford as Luke Skywalker. The story follows young farm boy Luke's journey to become the Jedi Knight and his quest for peace between humanity and the Sith Lords. Alongside him are Princess Leia, Han Solo, Obi-Wan Kenobi, and Darth Vader. The movie features iconic characters like the Rebel Alliance, the Sith Lords, and the iconic lightsaber. It was groundbreaking for its time due to its groundbreaking special effects, including CGI, and its influence on popular culture. The plot culminated in a climactic battle against the Galactic Empire. "Star Wars" has since grown into an enduring franchise with sequels, prequels, spin-offs, and merchandise.
Answer (KR260 PL) : "Star Wars," written by George Lucas, is the original franchise created by Lucasfilm. It centers around a young farm boy named Luke Skywalker who discovers he is Darth Vader's son. The story follows his journey to become the Jedi Knight, battling various villains like the Sith Darth Vader, the Mandalorian, and the Rebel Alliance. Key themes include love, sacrifice, and the battle between good and evil. The movie also features iconic characters such as Princess Leia, Han Solo, and Obi-Wan Kenobi. Its success has had a lasting impact on popular culture and continues to be celebrated for its groundbreaking storytelling and special effects.
Metrics           : TF Top-1: 93.7% | TF Top-5: 100.0% | SemCos: 87.2% | ROUGE-L: 30.1% | WordSim: 26.8%
-----
WAV               : 19_alpacaaudio.wav [OOD New (15-20)]
Question          : Suggest ways to reduce daily water use by households.
Answer (FP32 GPU) : One effective way to reduce daily water use is by installing low-flow showerheads and faucets, which can significantly decrease the amount of water wasted throughout the day. Another tip is to take shorter showers and turn off the tap while brushing your teeth or shaving. Additionally, using a broom instead of a hose for cleaning driveways and sidewalks can help conserve water. Fixing any leaks promptly also ensures that less water is wasted. Finally, consider taking shorter showers and turning off the tap when you're not using it. These small changes can add up over time to make a big difference in conserving water.
Answer (KR260 PL) : One effective way to reduce daily water use is by installing low-flow showerheads and faucets, which can significantly decrease the amount of water you use. Another tip is to take shorter showers and turn off the tap while brushing your teeth or washing dishes. Additionally, using a broom instead of a hose for cleaning driveways and sidewalks can save water. Fixing any leaks promptly ensures that water is not wasted throughout the day. Lastly, consider using drought-resistant plants in landscaping to minimize the need for frequent watering. These small changes can collectively make a big difference in conserving water!
Metrics           : TF Top-1: 94.0% | TF Top-5: 100.0% | SemCos: 97.2% | ROUGE-L: 75.4% | WordSim: 75.7%
-----
WAV               : 20_alpacaaudio.wav [OOD New (15-20)]
Question          : Classify the following movie genres: comedy, action, drama.
Answer (FP32 GPU) : Comedy is typically categorized as entertainment, while action is classified as adventure or physical comedy. Drama refers to the genre of storytelling that involves realistic portrayal of human life and emotions.
Answer (KR260 PL) : Comedy is a genre, Action is an activity or movie, Drama is a type of film, and Science Fiction is not a genre but a branch of entertainment.
Metrics           : TF Top-1: 81.8% | TF Top-5: 100.0% | SemCos: 79.8% | ROUGE-L: 27.1% | WordSim: 27.1%
-----
```
