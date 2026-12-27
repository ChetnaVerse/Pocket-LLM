"""python preview.py frames.bin out.gif [sheet.png]: turn test/preview.c frames into a GIF that plays
at the board's timing, drawn like a 0.96 inch two-colour OLED (yellow header, blue body)."""
import struct, sys
from PIL import Image
S = 4  # pixels per OLED pixel
data = open(sys.argv[1], 'rb').read(); size = 4 + 128 * 64
frames = [(struct.unpack('I', data[i:i + 4])[0], data[i + 4:i + size]) for i in range(0, len(data), size)]
def img(px):
    im = Image.new('RGB', (128 * S, 64 * S), (8, 10, 14))
    on = [(255, 214, 64) if y < 16 else (90, 190, 255) for y in range(64)]
    for y in range(64):
        for x in range(128):
            if px[y * 128 + x]: im.paste(on[y], (x * S, y * S, x * S + S - 1, y * S + S - 1))
    return im
ims = [img(px) for _, px in frames]
durs = [max(20, frames[i + 1][0] - frames[i][0]) for i in range(len(frames) - 1)] + [2500]
ims[0].save(sys.argv[2], save_all=True, append_images=ims[1:], duration=durs, loop=0)
print(len(ims), 'frames,', sum(durs) / 1000, 's')
if len(sys.argv) > 3:  # a contact sheet of moments: splash, idle, setup, wait, punchline, laugh, done
    pick = sorted(set([0, 20, 60, len(frames) // 3, len(frames) // 2, 2 * len(frames) // 3, len(frames) - 30, len(frames) - 1]))
    sheet = Image.new('RGB', (128 * S * 2 + 12, (64 * S + 12) * ((len(pick) + 1) // 2)), (40, 40, 40))
    for k, i in enumerate(pick):
        sheet.paste(ims[i], ((k % 2) * (128 * S + 12), (k // 2) * (64 * S + 12)))
    sheet.save(sys.argv[3])
