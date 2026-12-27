"""Build a family-friendly joke file for training: one joke per block, setup line then punchline line.
python prepare.py dad_train.csv dad_test.csv shortjokes.csv  ->  jokes.txt
Sources: shuttie/dadjokes (from Kaggle "Reddit Dad Jokes", CC0) and Kaggle "Short Jokes" (ODbL)."""
import csv, html, re, sys, random

# Anything adult, crude, violent, about religion, ethnicity, politics, drink or drugs is left out.
BLOCK = r'''sex\w*|porn\w*|nud(e|ist)\w*|naked|boob\w*|breast\w*|nipple\w*|penis\w*|vagina\w*|dick\w*|cock\w*|balls|testic\w*|ass|asses|arse\w*|butt\w*|
f+u+c+k\w*|shit\w*|damn\w*|hell|bitch\w*|bastard\w*|crap\w*|piss\w*|wtf|stfu|nsfw|horny|orgasm\w*|condom\w*|viagra|erect\w*|virgin\w*|hooker\w*|prostitut\w*|stripper\w*|
strip|kink\w*|thong\w*|bra|bras|panties|underwear|lingerie|seduc\w*|lust|sexy|hot\s+(girl|chick|wife)|chick\w*|babe|mistress\w*|affair\w*|cheat\w*|divorc\w*|
pregnan\w*|abort\w*|period|tampon\w*|rape\w*|molest\w*|pedo\w*|incest|
drunk\w*|beer\w*|wine\w*|vodka|whisk(e)?y|alcohol\w*|booze|tequila|bar|bars|bartender\w*|pub|weed|marijuana|stoned|baked|high|cocaine|heroin|meth|drug\w*|smok\w*|cigar\w*|
kill\w*|murder\w*|dead|death|die|died|dies|dying|suicid\w*|gun\w*|shoot\w*|shot|bomb\w*|terror\w*|isis|war|wars|nazi\w*|hitler|holocaust|genocid\w*|slave\w*|blood\w*|corpse\w*|funeral\w*|coffin\w*|
cancer|aids|hiv|disabl\w*|retard\w*|autis\w*|blind|deaf|midget\w*|dwarf\w*|cripple\w*|fat|obese|ugly|stupid|idiot\w*|moron\w*|dumb\w*|
god|gods|jesus|christ\w*|church\w*|pope|priest\w*|nun|nuns|bible|religio\w*|muslim\w*|islam\w*|jew\w*|jewish|hindu\w*|buddh\w*|allah|satan\w*|devil\w*|
mexic\w*|chinese|china|asian\w*|african\w*|black\s+(man|guy|people|person)|white\s+(man|guy|people|person)|indian\w*|arab\w*|irish\w*|polish|redneck\w*|gay\w*|lesbian\w*|trans\w*|queer|
trump\w*|biden|obama\w*|clinton\w*|bernie|hillary|republican\w*|democrat\w*|politic\w*|israel\w*|syria\w*|iran\w*|iraq\w*|russia\w*|putin|korea\w*|
blonde\w*|wife|wives|husband\w*|girlfriend\w*|boyfriend\w*|marri\w*|wedding\w*|honeymoon\w*|ex|mother-in-law|in-laws|date|dated|dating|bed|bedroom|
poop\w*|pee|peed|toilet\w*|fart\w*|vomit\w*|puke\w*|diarrh\w*|constipat\w*|
reddit|upvote\w*|repost\w*|karma|edit|tl;dr|http\w*|www|r/|
black|white|brown|race|racis\w*|gang\w*|crip\w*|orphan\w*|paralymp\w*|prison\w*|jail\w*|cop|cops|police\w*|lawyer\w*|
greek\w*|boys|kid|kids|child|children|baby|babies|mourning|blow\w*|sucks?|suck\w*|wet|ladies|lady|girl|girls|woman|women|
mom|mother|mama|your\s+mom|yo\s+mama|difference\s+between|nigg\w*|\w*phobia|hate\w*|wrist|fist|hit|beat\w*|punch\w*|stab\w*|hang\w*|lynch\w*|head|nuts|bone\w*|lmfao|lol|lmao|haha\w*|asshole\w*|naval|infant\w*|feminis\w*|gypsy|german\w*|japan\w*|italian\w*|kamikaze|rabbi\w*|synagogue|judaism|preacher\w*|pray\w*|hitler\w*|weapon\w*|cannibal\w*|frat|masturbat\w*|sperm\w*|helen|keller|blaze|420|whitney|epstein|michael\s+j|parkinson\w*|get\w*\s+head|give\w*\s+head|anal|rectum|colon|semen|spit|swallow\w*|lick\w*|moan\w*|wank\w*|jerk\w*|dirty|knob\w*|pussy|pussies|tit|tits|\w*hole|holes|69|morning\s+wood|wheelchair\w*|herpes|pol\s+pot|dysfunction|std|stds|wiener\w*|willy|pecker\w*|naughty|spank\w*|strip\w*'''
BLOCK_RE = re.compile(r'\b(' + BLOCK.replace('\n', '') + r')\b', re.I)
QWORDS = ('why', 'what', 'how', 'where', 'who', 'when', 'which', 'did', 'do', 'does', 'have', 'has', 'is', 'are', 'can', 'knock')

def clean(s):
    s = html.unescape(s).replace('\u2019', "'").replace('\u2018', "'").replace('\u201c', '"').replace('\u201d', '"').replace('\u2026', '...')
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def ok(setup, punch):
    text = setup + ' ' + punch
    return (8 <= len(setup) <= 110 and 2 <= len(punch) <= 80 and text.isascii()
            and not BLOCK_RE.search(text) and not re.match(r'(q|a)\s*[:.]', text, re.I) and not re.search(r'[\[\]#@*{}<>|_~^\\]', text))

def tidy_setup(s):
    s = s.rstrip(' .,:;-')
    if s.lower().split(' ')[0] in QWORDS and not s.endswith('?'): s += '?'
    return s

jokes, seen = [], set()
def add(setup, punch, src):
    setup, punch = clean(setup), clean(punch)
    if not ok(setup, punch): return
    setup = tidy_setup(setup)
    if punch[0].islower(): punch = punch[0].upper() + punch[1:]
    key = re.sub(r'\W', '', (setup + punch).lower())
    if key in seen: return
    seen.add(key); jokes.append((setup, punch, src))

for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path, encoding='utf-8')))
    if 'question' in rows[0]:                        # dad jokes: already split in two
        for r in rows: add(r['question'], r['response'], 'dad')
    else:                                            # short jokes: keep "setup? punchline" ones
        for r in rows:
            m = re.match(r"^((?:what do you call|why did the|why do|why does|what did the|how do you|how does|what do|where do|what kind of|what is|what's)\b.{4,100}?\?)\s+(\S.{1,80})$", clean(r['Joke']), re.I)
            if m: add(m.group(1), m.group(2), 'short')

random.seed(7); random.shuffle(jokes)
with open('jokes.txt', 'w', encoding='utf-8') as f:
    for s, p, _ in jokes: f.write(f'{s}\n{p}\n<|endoftext|>\n')
print(len(jokes), 'jokes:', sum(j[2] == 'dad' for j in jokes), 'dad,', sum(j[2] == 'short' for j in jokes), 'short')
