"""No real images or labels needed."""
import hashlib
from io import BytesIO
import json
import unittest
from zipfile import ZipFile

from merge_spot_reviews import merge


def example():
    key = 'b' * 64
    tasks = [dict(key=key, previous=i, polygon=[[i, 1], [i, 3], [i+1, 3]]) for i in range(6)]
    digest = hashlib.sha256(json.dumps(tasks).encode()).hexdigest()
    pack = BytesIO()
    with ZipFile(pack, 'w') as z:
        z.writestr('spot-map.json', json.dumps(dict(pack=digest, tasks=tasks)))
        frame = dict(source_sha256=key, status='draft', pending=list(range(6)),
                     original=[t['polygon'] for t in tasks], objects=[])
        z.writestr('drafts/'+key+'.json', json.dumps(frame))
    return pack, dict(format='kaiko-spot-v1', pack=digest, answers=list(range(6)))


class SpotTests(unittest.TestCase):
    def test_only_single_animal_answers_add_objects(self):
        pack, answer = example()
        result = merge(pack, json.dumps(answer).encode())
        with ZipFile(result) as z:
            frame = json.loads(z.read('drafts/'+'b'*64+'.json'))
            self.assertEqual(frame['status'], 'draft')
            self.assertEqual(frame['pending'], [0, 4, 5])
            self.assertEqual([o['visibility'] for o in frame['objects']], ['full', 'partial'])
            self.assertEqual([o['review_status'] for o in frame['objects']], ['presence_only']*2)
            self.assertEqual(json.loads(z.read('summary.json'))['rejected'], 1)
        with self.assertRaises(ValueError):
            merge(result, json.dumps(answer).encode())

    def test_reject_wrong_pack_and_invalid_answers(self):
        for invalid in [dict(pack='wrong'), dict(answers=[1]), dict(answers=[True]*6),
                        dict(answers=[6]*6)]:
            pack, answer = example()
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                merge(pack, json.dumps({**answer, **invalid}).encode())


if __name__ == '__main__':
    unittest.main()
