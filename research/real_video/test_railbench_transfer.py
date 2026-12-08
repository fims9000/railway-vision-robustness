import io,json,zipfile
import numpy as np
from railbench_transfer import *

def test_source_provenance():
    rows=[
        dict(dataset_name='Hannover_BadBentheim',web_link='https://www.youtube.com/watch?v=abcdefghijk',note=''),
        dict(dataset_name='Leipzig_Hannover',web_link='https://youtu.be/abcdefghijk',note=''),
        dict(dataset_name='OSDaR23',web_link='https://youtu.be/abcdefghijk',note=''),
        dict(dataset_name='GAF',web_link='https://youtu.be/abcdefghijk',note=''),
        dict(dataset_name='Hamburg_Bremen',web_link='https://example.com',note='')]
    groups,ids=source_groups(rows)
    assert set(groups)=={'Hannover_BadBentheim','Leipzig_Hannover'}
    assert len(set(groups.values()))==1

def test_person_ignore_and_negative():
    x=dict(category_id=5,bbox=[1,2,10,20],ignore=0,iscrowd=0)
    assert person_gt([x],100,100).shape==(1,9)
    assert person_gt([dict(x,iscrowd=1)],100,100) is None
    assert person_gt([dict(x,ignore=1)],100,100) is None
    assert person_gt([dict(x,category_id=1)],100,100).shape==(0,9)

def test_val_not_train_or_test():
    b=io.BytesIO()
    doc=dict(images=[],annotations=[],categories=[dict(id=5,name='person')])
    with zipfile.ZipFile(b,'w') as z:
        for n in ('object/annotations_train.json','object/annotations_val.json','object/annotations_test.json'):
            z.writestr(n,json.dumps(doc))
    assert split_annotations(b.getvalue(),'val')[0]=='object/annotations_val.json'
    assert split_annotations(b.getvalue(),'train')[0]=='object/annotations_train.json'
    import pytest
    with pytest.raises(AssertionError):split_annotations(b.getvalue(),'test')
