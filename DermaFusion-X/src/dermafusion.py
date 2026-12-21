from pathlib import Path
import hashlib, json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import joblib
ROOT = Path(__file__).resolve().parents[1]
M = ROOT/'models'
PARTS = ['train','validation','test']

def audit(refresh=False):
    files = sorted(p for p in (ROOT/'datasets').rglob('*') if p.suffix.lower() in ['.jpg','.png','.jpeg'])
    cache = ROOT/'reports/image_hashes.csv'
    if refresh or not cache.exists():
        frame = pd.DataFrame([(p.relative_to(ROOT).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],columns=['path','digest'])
        frame.to_csv(cache,index=False)
    f = pd.read_csv(cache)
    assert f.path.tolist()==[p.relative_to(ROOT).as_posix() for p in files], 'Refresh hashes'
    f['dataset'] = f.path.str.split('/').str[1]
    f['name'] = f.path.str.split('/').str[-1]
    f['label'] = f.path.str.split('/').str[-2]
    f['split'] = f.path.str.split('/').str[-3].str.lower()
    cross = f.groupby('digest').dataset.transform('nunique')>1
    print('Rows shared across datasets',cross.sum())
    pad = f[f.dataset=='PAD_UFES_20']
    assert pad.name.is_unique
    meta = pd.read_csv(ROOT/'datasets/PAD_UFES_20/metadata.csv')
    rows = pd.concat([pd.read_csv(M/f'{part}_split.csv',dtype={'elevation':'str'}).assign(split=part) for part in PARTS], ignore_index=True)
    assert rows.patient_id.notna().all() and rows.groupby('patient_id').split.nunique().max()==1
    pd.testing.assert_frame_equal(rows.drop(columns='split').set_index('img_id').sort_index(),meta.set_index('img_id').sort_index(),check_dtype=False)
    rows = rows.merge(pad[['name','path','digest']],left_on='img_id',right_on='name',how='left',validate='1:1')
    assert rows.path.notna().all() and rows.groupby('digest').split.nunique().max()==1
    print('PAD extra copies and conflicting groups',rows.digest.duplicated().sum(),(rows.groupby('digest').diagnostic.nunique()>1).sum())
    rows[rows.digest.duplicated(False)].to_csv(ROOT/'reports/pad_review.csv',index=False)
    rows['label']=rows.diagnostic
    rows['eligible']=~rows.digest.duplicated(keep=False)
    data={'pad':rows}
    for key,folder,n in [('isic','ISIC_9_Classes',9),('mel','Melanoma_10000',2)]:
        a=f[(f.dataset==folder)&~cross].copy()
        assert set(a.split)=={'train','test'}
        conflict=a.groupby('digest').label.transform('nunique')>1
        a[conflict].to_csv(ROOT/f'reports/{key}_conflicts.csv',index=False)
        b=a[~conflict].sort_values('split').drop_duplicates('digest').copy()
        print(key,len(a),'conflicting rows',conflict.sum(),'other copies removed',len(a)-conflict.sum()-len(b))
        t=b[b.split=='train']
        _,v=train_test_split(t.index,test_size=.15,stratify=t.label,random_state=42)
        b.loc[v,'split']='validation'
        assert b.label.nunique()==n
        data[key]=b
    for key,d in data.items():
        counts=pd.crosstab(d.label,d.split)[PARTS]
        assert (counts.train>0).all()
        if (counts==0).any().any():
            print('WARNING: missing class support. Do not claim full coverage.')
        print(key,counts,sep='\n')
        d[['path','label','split','digest']+(['eligible'] if key=='pad' else [])].to_csv(ROOT/f'reports/{key}_manifest.csv',index=False)
    return data

def clinical(d):
    cols='age gender region fitspatrick skin_cancer_history cancer_history diameter_1 diameter_2 itch grew hurt changed bleed elevation'.split()
    num=['age','diameter_1','diameter_2']
    cat=[k for k in cols if k not in num]
    x=d[cols].replace(['UNK','Unknown','unknown','N/A','NA',''],np.nan)
    tr=d.split=='train'
    med=x.loc[tr,num].median()
    a=x[num].fillna(med)
    b=x[cat].astype('string').fillna('Unknown')
    scale=StandardScaler().fit(a[tr])
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(b[tr])
    return np.column_stack([scale.transform(a),enc.transform(b),x.isna()]).astype('float32'),(cols,med,scale,enc)

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [224, 224]
    )

    image = tf.cast(image, tf.float32)

    return image, label

print("Image Loading Function Created Successfully")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.keras.utils.set_random_seed(42)

IMAGE_SIZE = 224
PATCH_SIZE = 16
CHANNELS = 3

NUM_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2

EMBEDDING_DIM = 128
NUM_HEADS = 4
KEY_DIM = EMBEDDING_DIM // NUM_HEADS

TRANSFORMER_LAYERS = 4


@keras.utils.register_keras_serializable()
class PatchExtraction(layers.Layer):

    def __init__(self, patch_size=16, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):

        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID"
        )

        patch_dims = patches.shape[-1]

        return tf.reshape(
            patches,
            [tf.shape(images)[0], -1, patch_dims]
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "patch_size": self.patch_size
        })

        return config

print("Patch Extraction Layer Created")

@keras.utils.register_keras_serializable()
class PatchEncoder(layers.Layer):

    def __init__(
        self,
        num_patches,
        embedding_dim,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.num_patches = num_patches
        self.embedding_dim = embedding_dim

        self.projection = layers.Dense(
            embedding_dim
        )

        self.position_embedding = layers.Embedding(
            input_dim=num_patches,
            output_dim=embedding_dim
        )

    def call(self, patches):

        positions = tf.range(
            start=0,
            limit=self.num_patches,
            delta=1
        )

        return (
            self.projection(patches) +
            self.position_embedding(positions)
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "num_patches": self.num_patches,
            "embedding_dim": self.embedding_dim
        })

        return config

print("Patch Encoder Created Successfully")

def transformer_encoder(inputs):

    x1 = layers.LayerNormalization(
        epsilon=1e-6
    )(inputs)

    attention = layers.MultiHeadAttention(
        num_heads=NUM_HEADS,
        key_dim=KEY_DIM,
        dropout=0.1
    )(x1, x1)

    x2 = layers.Add()([
        inputs,
        attention
    ])

    x3 = layers.LayerNormalization(
        epsilon=1e-6
    )(x2)

    x3 = layers.Dense(
        256,
        activation="gelu"
    )(x3)

    x3 = layers.Dropout(0.1)(x3)

    x3 = layers.Dense(
        EMBEDDING_DIM
    )(x3)

    x3 = layers.Dropout(0.1)(x3)

    outputs = layers.Add()([
        x2,
        x3
    ])

    return outputs

print("Transformer Encoder Created Successfully")

def build_vit_model(NUM_CLASSES):

    inputs = keras.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
    )

    x = layers.Rescaling(1.0 / 255)(inputs)

    x = PatchExtraction(PATCH_SIZE)(x)

    x = PatchEncoder(
        NUM_PATCHES,
        EMBEDDING_DIM
    )(x)

    for _ in range(TRANSFORMER_LAYERS):

        x = transformer_encoder(x)

    x = layers.LayerNormalization(
        epsilon=1e-6
    )(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dropout(0.3)(x)

    x = layers.Dense(
        128,
        activation="gelu"
    )(x)

    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )(x)

    return keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="Skin_Cancer_Vision_Transformer"
    )



def image_model(n, source=None):
    if source is None:
        return build_vit_model(n)
    base=keras.models.load_model(source,compile=False)
    return keras.Model(base.input,layers.Dense(n,name=f'head_{n}',activation='softmax')(base.layers[-2].output))

def fusion(source):
    vit=keras.models.load_model(source,compile=False)
    mlp=keras.models.load_model(M/'best_mlp_model.keras',compile=False)
    vit.trainable=mlp.trainable=False
    tokens=next(l.input for l in vit.layers if isinstance(l,layers.GlobalAveragePooling1D))
    features=mlp.get_layer('clinical_features').output
    query=layers.Reshape((1,128))(layers.Dense(128,name='clinical_query')(features))
    attended,scores=layers.MultiHeadAttention(4,32,name='cross_attention')(query,tokens,return_attention_scores=True)
    merged=layers.Concatenate()([layers.Flatten()(attended),features,layers.GlobalAveragePooling1D()(tokens)])
    out=layers.Dense(6,name='fusion_scores',activation='softmax')(layers.Dropout(.3,name='fusion_dropout')(merged))
    return keras.Model([vit.input,mlp.input],out)

def batch(d,part,paired=False):
    idx=(d.split==part).to_numpy()
    if "eligible" in d: idx = idx & d.eligible.to_numpy()
    paths=[str(ROOT/p) for p in d.path[idx]]
    labels=pd.Categorical(d.label,categories=sorted(d.label.unique())).codes[idx].astype('int32')
    def read(p):
        return load_image(p,0)[0]
    if paired:
        ds=tf.data.Dataset.from_tensor_slices((paths,clinical(d)[0][idx],labels))
        fn=lambda p,c,y: ((read(p),c),y)
    else:
        ds=tf.data.Dataset.from_tensor_slices((paths,labels))
        fn=lambda p,y: (read(p),y)
    if part=='train':
        ds=ds.shuffle(len(paths),seed=42)
    return ds.map(fn,num_parallel_calls=2).batch(8).prefetch(1)

def fit(model,d,out,epochs=10,paired=False,lr=1e-4):
    out.mkdir(parents=True,exist_ok=False)
    names=sorted(d.label.unique())
    (out/'classes.json').write_text(json.dumps(names))
    if paired:
        joblib.dump(clinical(d)[1],out/'clinical.joblib')
    train=d[d.split=='train']
    if 'eligible' in train: train=train[train.eligible]
    weights=compute_class_weight('balanced',classes=np.array(names),y=train.label.to_numpy())
    model.compile(keras.optimizers.Adam(lr),'sparse_categorical_crossentropy',metrics=['accuracy'])
    model.fit(batch(d,'train',paired),validation_data=batch(d,'validation',paired),
              epochs=epochs,class_weight=dict(enumerate(weights)),callbacks=[
              keras.callbacks.ModelCheckpoint(str(out/'best.keras'),save_best_only=True),
              keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True),
              keras.callbacks.CSVLogger(str(out/'history.csv'))])
    return out/'best.keras'

def evaluate(path,d,out,paired=False):
    model=keras.models.load_model(path,compile=False)
    names=sorted(d.label.unique())
    prob=model.predict(batch(d,'test',paired))
    test=d[d.split=='test']
    y=test.label.to_numpy()
    if 'eligible' in test: test=test[test.eligible]
    pred=np.array(names)[prob.argmax(1)]
    report=classification_report(y,pred,labels=names,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/'metrics.csv')
    pd.DataFrame(confusion_matrix(y,pred,labels=names),index=names,columns=names).to_csv(out/'confusion.csv')
    pd.DataFrame(prob,columns=names).assign(path=test.path.to_numpy(),actual=y,predicted=pred).to_csv(out/'predictions.csv',index=False)
    return {'accuracy':float((y==pred).mean()),'macro_f1':report['macro avg']['f1-score'] if len(set(y))==len(names) else None}

def explain(model,d):
    import matplotlib.pyplot as plt
    inputs,_=next(iter(batch(d,'test',True)))
    probe=keras.Model(model.inputs,[model.output,model.get_layer('cross_attention').output[1]])
    p,w=probe(inputs,training=False)
    plt.imshow(inputs[0][0].numpy()/255)
    plt.imshow(w[0,:,0,:].numpy().mean(0).reshape(14,14),extent=(-.5,223.5,223.5,-.5),alpha=.45,cmap='inferno')
    plt.title('Clinical attention | predicted '+sorted(d.label.unique())[int(tf.argmax(p[0]))])
    plt.axis('off')
    plt.show()
