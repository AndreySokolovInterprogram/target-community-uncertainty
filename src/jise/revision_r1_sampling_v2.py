"""Replay the rejected v2 draw for the sampling log, not for annotation.

Use a private, headerless UTF-8 CSV export in the order vk_id, name, description,
is_closed (Postgres f/t), deactivated. The optional broad title prefilter is
replace(lower(name), 'ё', 'е') ~ PREFILTER. Only whole-word matches count.
A: recipes and cooking. B: food products and pastry education. C: discounts,
directories and couriers with food context. Resolve overlapping types C > B > A
and retain the lowest numeric ID among duplicate texts. No manual replacements.
The title relevance check is separate from delivery annotation.
"""
import csv
import random
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from jise.common import RAW, norm_text

PREFILTER = 'рецепт|готовим|кулинар|кух|повар|выпеч|вкусняш|мукбанг|обзор|продукт|мяс|рыб|морепродукт|мед|сыр|орех|ча[йяеюи]|кофе|спец|ингредиент|полуфабрикат|кондитер|промокод|купон|скид|акци|агрегатор|каталог|курьер'
SEED = 2027
quota = {'A': 100, 'B': 80, 'C': 60}

def words(text):
    return ' '.join(re.findall('[^\\W_]+', text.casefold().replace('ё', 'е')))

def whole(expr):
    return re.compile('\\b(?:' + expr + ')\\b').search
noun = '(?:а|у|ом|е|ы|и|ов|ам|ами|ах)?'
food = 'ед(?:а|ы|е|у|ой|ою)|ресторан' + noun + '|продукт' + noun + '|пицц(?:а|ы|е|у|ой|ою|ам|ами|ах)?|суши'
a = whole('рецепт' + noun + '|готовим|кулинари(?:я|и|ю|ей|ею)|кулинарн(?:ый|ого|ому|ым|ом|ая|ую|ой|ою|ое|ые|ых|ыми)|кух(?:ня|ни|не|ню|ней|нею|онь|ням|нями|нях)|повар(?:а|у|ом|е|ов|ам|ами|ах)?|выпеч(?:ка|ки|ке|ку|кой|кою|ек|кам|ками|ках)|вкусняш(?:ка|ки|ке|ку|кой|кою|ек|кам|ками|ках)|мукбанг' + noun + '|обзор' + noun + ' еды')
b = whole('продукт' + noun + '|мяс(?:о|а|у|ом|е)|рыб(?:а|ы|е|у|ой|ою|ам|ами|ах)?|морепродукт' + noun + '|мед(?:а|у|ом|е|ы|ов|ам|ами|ах)?|сыр' + noun + '|орех' + noun + '|ча(?:й|я|ю|ем|е|и|ев|ям|ями|ях)|кофе|специ(?:я|и|ю|ей|й|ям|ями|ях)|ингредиент' + noun + '|полуфабрикат' + noun + '|все для кондитер(?:а|ов)|кондитерск(?:ая|ой|ую|ие|их|им|ими|ого|ий|ом|ому) (?:школ(?:а|ы|е|у|ой|ам|ами|ах)?|курс' + noun + ')|курсы кондитер(?:а|ов)')
c = whole('промокод' + noun + '|купон' + noun + '|скид(?:ка|ки|ку|ке|кой|ок|кам|ками|ках)|акци(?:я|и|ю|ей|й|ям|ями|ях)|агрегатор' + noun + '|каталог' + noun + '|курьер' + noun)
context = whole(food)
exclude = whole('корм' + noun + '|для (?:собак|кошек)|одежд(?:а|у|ы|е|ой)|цвет(?:ы|ов|ам|ами|ах)|цвет(?:ок|ка|ку|ком|ке|ки|ков|кам|ками|ках)|мыл(?:о|а|у|ом|е)|косметик(?:а|и|у|е|ой)|ваканси(?:я|и|ю|ей|й|ям|ями|ях)|работ(?:а|ы|е|у|ой|ам|ами|ах)?|объявлени(?:е|я|й|ю|ем|и|ям|ями|ях)|отел(?:ь|я|ю|ем|е|и|ей|ям|ями|ях)')


def draw(source):
    raw = pd.read_excel(RAW / 'vk_groups_dataset.xlsx').fillna('')
    seen_id = set(raw['ID_группы'].astype(int))
    seen_text = {norm_text(a + '\n' + b) for a, b in zip(raw['Название'], raw['Описание'])}
    counts = {s: Counter() for s in ['title', 'matched', 'eligible', 'outside_training', 'unique_assigned', 'sampled']}
    rows = []
    with Path(source).open(encoding='utf-8', newline='') as stream:
        for i, n, d, closed, inactive in csv.reader(stream):
            title = words(n)
            text = n + '\n' + d
            s = text.lower()
            initial = [t for t, test in zip('ABC', (a, b, c)) if test(title)]
            counts['title'].update(initial)
            matched = [t for t in initial if t != 'C' or context(title) or context(words(d))]
            counts['matched'].update(matched)
            if exclude(title):
                matched = [t for t in matched if t == 'C']
            if not matched or closed != 'f' or inactive.strip() or (len(d.strip()) < 30):
                continue
            if len(re.findall('[а-яё]', s)) < max(20, sum((ch.isalpha() for ch in s)) * 0.5):
                continue
            counts['eligible'].update(matched)
            key = norm_text(text)
            if int(i) in seen_id or key in seen_text:
                continue
            counts['outside_training'].update(matched)
            rows.append((int(i), n, d, key, matched))
    by = {t: [] for t in quota}
    for i, n, d, key, m in sorted(rows):
        if i in seen_id or key in seen_text:
            continue
        seen_id.add(i)
        seen_text.add(key)
        t = max(m)
        by[t].append((i, n, d, t))
        counts['unique_assigned'][t] += 1
    rng = random.Random(SEED)
    chosen = []
    for t in by:
        chosen += rng.sample(by[t], min(len(by[t]), quota[t]))
    rng.shuffle(chosen)
    counts['sampled'].update((x[-1] for x in chosen))
    return counts, chosen


if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    print(json.dumps(draw(parser.parse_args().source)[0], indent=2))
