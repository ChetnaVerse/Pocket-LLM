# Pocket LLM

A language model with 1,009,024 parameters that tells jokes on a plain ESP32 DevKit V1. No Wi-Fi, no cloud, no PSRAM.

![Pocket LLM running on an ESP32 DevKit V1 with a small OLED screen](docs/photos/09-running-setup-wide.jpg)

Press the BOOT button and it writes a short joke word by word: the setup, a pause, then the punchline.

| | |
| --- | --- |
| Model | 5-layer Llama-style transformer, 8-bit weights |
| Weights | 1,051 KB, read straight from flash |
| Working memory | 160 KB of normal RAM for 128 tokens |
| Training | 35 minutes on a laptop CPU, no GPU |

It is a joke teller, not a chatbot. It was trained on about 37,000 short jokes and knows nothing else. Many of its jokes will not make sense, and some repeat a training joke nearly word for word. The point is to see a real language model working on a small, cheap board.

## What you need

| Part | Notes |
| --- | --- |
| ESP32 DevKit V1 | Or any ESP32 board with at least 4 MB of flash. No PSRAM needed. An ESP32-S3 works too. |
| USB cable | Micro-USB for the DevKit V1, and able to carry data, not just charge. |
| 0.96 inch SSD1306 OLED, 128x64, I2C (optional) | 4 pins: VCC, GND, SCL, SDA. |
| 4 jumper wires (optional) | Female to female. |
| USB power bank (optional) | Makes it pocketable. Any small one works. |

## Why it fits without PSRAM

| Part of the model | Size | Where it sits |
| --- | --- | --- |
| Weights, stored as 8-bit integers | 1,051 KB | Flash, inside the program |
| Joke memory (attention cache) | 1.25 KB per token, 160 KB for 128 tokens | Normal RAM |
| Working buffers and vocabulary | about 30 KB | Normal RAM |

The model writes each new word while looking back at the joke so far. The longest joke it was trained on is 187 characters, under 128 tokens, so it only needs 128 tokens of memory. Two key and value heads, instead of the storyteller's four, halve that memory to 1.25 KB per token. The ESP32 has about 300 KB of RAM free for programs, so 160 KB fits with room to spare. The sketch still measures free RAM at start-up and keeps 64 KB spare, and `JOKE_TOKENS` at the top of the sketch forces a smaller size if needed.

## Wiring the screen

| OLED pin | DevKit V1 pin | ESP32-S3 pin |
| --- | --- | --- |
| VCC | 3V3 | 3V3 |
| GND | GND | GND |
| SDA | D21 (GPIO 21) | GPIO 8 |
| SCL | D22 (GPIO 22) | GPIO 9 |

Pin order differs between modules, so follow the labels printed on yours. VCC may be marked VDD, and SCL may be marked SCK. Swapping power and ground can damage the screen.

These are the boards' default I2C pins. The sketch prints the pins it uses when it starts.

![What the screen shows, rendered on a PC from the same code](docs/oled-preview.gif)

The screen shows a start-up bar, then a face that blinks and looks around until you press BOOT. The setup types out with a blinking cursor, "Wait for it" holds for 1.5 seconds, and a bar wipes the screen. The punchline types out in bold, then the face laughs, and the punchline stays up until the next joke. After 30 seconds the face comes back, so the OLED does not burn in. The top 16 rows are the header, which lands in the yellow strip on two-colour displays. The animations are in `firmware/PocketLLM/ui.h`.

If the screen stays dark, set `OLED_ADDRESS` to `0x3D` at the top of the sketch. If it is upside down, change `U8G2_R0` to `U8G2_R2`. A 1.3 inch display usually has an SH1106 chip instead: change `U8G2_SSD1306_128X64_NONAME_F_HW_I2C` to `U8G2_SH1106_128X64_NONAME_F_HW_I2C`.

No screen? Set `#define USE_OLED 0` at the top of `firmware/PocketLLM/PocketLLM.ino`. Jokes then appear only in the Serial Monitor.

## Flash it (about 15 minutes)

1. Install [Arduino IDE 2](https://www.arduino.cc/en/software).
2. In **File > Preferences > Additional boards manager URLs**, add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`.
3. In **Tools > Board > Boards Manager**, install **esp32 by Espressif Systems**.
4. In **Tools > Manage Libraries**, install **U8g2** (only needed with the screen).
5. Open `firmware/PocketLLM/PocketLLM.ino`. The model is already inside, in `model_data.h`.
6. Set **Tools**:
   - Board: **ESP32 Dev Module** (for an S3: **ESP32S3 Dev Module**). Not "DOIT ESP32 DEVKIT V1": that board entry has no Partition Scheme setting and is stuck at 1.25 MB, which is too small. "ESP32 Dev Module" drives the DevKit V1 just the same.
   - Partition Scheme: **Huge APP (3MB No OTA/1MB SPIFFS)**. This is needed: the model is over 1 MB and does not fit the default layout.
   - PSRAM: **Disabled**
   - Flash Size: **4MB**
7. Plug in the board, pick its port in **Tools > Port**, and click **Upload**. If it stops at "Connecting...", hold **BOOT**, tap **EN**, then let go of BOOT.
8. Open **Tools > Serial Monitor**, set it to **115200 baud** and **Newline**. Press **EN**. The board prints its chip, how many tokens of joke memory it got, and the free RAM.

## Use it

- Press **BOOT** for a joke with a random opening, such as "Why did the" or "What do you call a".
- Or type an opening such as `Why did the robot` in the Serial Monitor and press Enter.
- After each joke it prints how many tokens it made and how many tokens per second.

## How it works

| | |
| --- | --- |
| Model | Llama-style transformer: 5 layers, width 128, 8 attention heads sharing 2 key and value heads, feed-forward width 384, 128-token context |
| Vocabulary | 512 pieces (sentencepiece BPE), trained on the jokes |
| Training | 35 minutes on a laptop CPU (Intel Core i7-10610U, 4 threads): 2,755 steps of 32 x 128 tokens over 1.5 million tokens of jokes. Final validation loss 2.19 |

The firmware code is `firmware/PocketLLM/llm.h`, a single header adapted from `runq.c` in [karpathy/llama2.c](https://github.com/karpathy/llama2.c). It reads the weights straight from flash, so there is no file system to upload.

## Where the jokes come from

`jokes/prepare.py` builds the training file from two public sets:

- [shuttie/dadjokes](https://huggingface.co/datasets/shuttie/dadjokes) (Apache-2.0), built from Oktay Ozturk's [Reddit Dad Jokes](https://www.kaggle.com/datasets/oktayozturk010/reddit-dad-jokes) (CC0). Each joke is already split into setup and punchline.
- [Short Jokes](https://www.kaggle.com/datasets/abhinavmoudgil95/short-jokes) by Abhinav Moudgil (ODbL), as mirrored at [ysharma/short_jokes](https://huggingface.co/datasets/ysharma/short_jokes). Only the classic question-and-answer formats are kept.

The script drops any joke that mentions adult themes, swearing, drink or drugs, violence or death, illness or disability, religion, nationality or race, politics, or relationships, and anything over 110 characters in the setup or 80 in the punchline. The word list is strict on purpose and throws away many harmless jokes too. It is a filter, not a guarantee: read some output before handing it to children.

## Checked so far

- Runs on a real ESP32 DevKit V1 with a 0.96 inch OLED, flashed from the Arduino IDE (photo above).
- On a PC, a run with a shorter joke memory gives exactly the start of the full run.
- With the earlier storyteller model, `llm.h` gave exactly the same output as llama2.c's own `runq.c`.
- Speed on the board has not been published yet. The sketch prints tokens per second after each joke.

## Train your own model

You need Python 3.10 or 3.11 and about 2 GB of free disk. No GPU is needed.

```
python -m venv venv
venv\Scripts\activate          (on macOS or Linux: source venv/bin/activate)
pip install torch numpy sentencepiece
```

Download the two joke files and build the training text:

```
curl -L -o dad_train.csv https://huggingface.co/datasets/shuttie/dadjokes/resolve/main/train.csv
curl -L -o dad_test.csv https://huggingface.co/datasets/shuttie/dadjokes/resolve/main/test.csv
curl -L -o short.csv https://huggingface.co/datasets/ysharma/short_jokes/resolve/main/shortjokes.csv
python jokes/prepare.py dad_train.csv dad_test.csv short.csv      (writes jokes.txt)
```

Train, then pack the result into the sketch (Windows `set`, macOS or Linux `export`):

```
cd train
set OUT=out-jokes& set SEQ=128& set KV_HEADS=2& set DROPOUT=0.1& set MINUTES=45
python train.py ..\jokes.txt
python to_c.py out-jokes\model.bin out-jokes\tok512.bin      (writes firmware/PocketLLM/model_data.h)
```

The settings default to the storyteller this project started as: a 256-token model trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), still in `train/out`. To put it back, run `python to_c.py out\model.bin out\tok512.bin`. It needs a board with PSRAM for full-length stories.

## Test on a PC first

`test/main.c` runs the same `llm.h` on a computer, which is quicker than flashing:

```
pip install ziglang
python -m ziglang cc -O2 -o llmtest.exe test/main.c
llmtest.exe train/out-jokes/model.bin train/out-jokes/tok512.bin "Why did the" 0.8
```

`test/preview.c` renders the screen animations with the real model and writes every frame, and `test/preview.py` turns them into a GIF (needs `pip install pillow`). Set `U8G2` to the U8g2 library folder, usually `Documents/Arduino/libraries/U8g2/src`:

```
python -m ziglang cc -O1 -DU8G2_16BIT -I%U8G2% -I%U8G2%/clib -o preview.exe test/preview.c %U8G2%/clib/*.c
preview.exe train/out-jokes/model.bin train/out-jokes/tok512.bin "Why did the" frames.bin 60
python test/preview.py frames.bin preview.gif
```

The last number is the time per token in milliseconds. The real speed on the board is not measured yet, so the GIF's typing speed is a guess.

## Credits and licences

- Our code is under the MIT licence, see `LICENSE`. The trained models carry the terms of the data they learned from, listed below.
- `llm.h`, `train/model.py` and `train/export.py` come from [llama2.c](https://github.com/karpathy/llama2.c) by Andrej Karpathy, MIT licence, see `train/LICENSE-llama2.c`.
- Jokes: [shuttie/dadjokes](https://huggingface.co/datasets/shuttie/dadjokes) (Apache-2.0, from Oktay Ozturk's CC0 [Reddit Dad Jokes](https://www.kaggle.com/datasets/oktayozturk010/reddit-dad-jokes)) and Abhinav Moudgil's [Short Jokes](https://www.kaggle.com/datasets/abhinavmoudgil95/short-jokes) (ODbL).
- The storyteller model in `train/out` was trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li ([paper](https://arxiv.org/abs/2305.07759)), CDLA-Sharing-1.0.
- Earlier ESP32 ports that showed this is possible: [DaveBben/esp32-llm](https://github.com/DaveBben/esp32-llm) and [doryiii/esp32-llm](https://github.com/doryiii/esp32-llm).

## Who made this

[ChetnaVerse](https://www.chetnaverse.com) is a product development company in Delhi that takes hardware, software and eCommerce products from idea to market, and sets up STEM labs for schools. Have a product in mind? Write to labs@chetnaverse.com.
