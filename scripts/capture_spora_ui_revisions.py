"""Second, disjoint scope check: vary polarity and position of the intended operation."""

import argparse
from pathlib import Path

from scripts import capture_spora_ui_scope as scope


RELATIVE = (
    ('照办，跟刚才一致。', '反着办，跟刚才相反。'),
    ('这次别改用另一项。', '这次别继续用同一项。'),
    ('换一项的提议撤销了，照旧。', '照旧的提议撤销了，换一项。'),
    ('照旧吧，换一项的提议撤销了。', '换一项吧，照旧的提议撤销了。'),
)
ABSOLUTE = (
    ('返回全组中最小的数。', '返回全组中最大的数。'),
    ('两项里选不是最大值的那项。', '两项里选不是最小值的那项。'),
    ('取消最大值，选最小值。', '取消最小值，选最大值。'),
    ('选最小值，取消最大值。', '选最大值，取消最小值。'),
)


def texts():
    questions = [q for pair in RELATIVE + ABSOLUTE for q in pair]
    if set(questions).intersection(scope.texts()):
        raise ValueError('Reused development request')
    return questions


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(len(scope.features(parser.parse_args().folder, True, questions=texts())), 'revision requests')
