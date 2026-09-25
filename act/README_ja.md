# 学習コード imitate_episodes.py

+ **ACT** Action Chunking with Transformers

+ CVAE（conditional variational autoencoder）の形式で学習する生成モデル。入力された観測値から予測アクションを生成する。


# 1 データ処理

+ 学習では、補助アームの関節角と画像を組み合わせてモデルへの入力となる現在の観測値を作り、メインアームの関節角を次のアクションのラベルとして使用する。
+ そのため、収集するデータにはメインアームのアクション、補助アームのqpos、画像が含まれる。


`class ACTPolicy(nn.Module)` では、以下のようにqposと画像を入力、actionsをラベルとして扱う。
~~~python
# 1 class ACTPolicy(nn.Module) では
# 以下のように、qposとimageが入力、actionsがラベルとなる
a_hat, is_pad_hat, (mu, logvar) = self.model(qpos, image, env_state, actions, is_pad)
total_kld, dim_wise_kld, mean_kld = kl_divergence(mu, logvar)
            
loss_dict = dict()
all_l1 = F.l1_loss(actions, a_hat, reduction='none')

# 2 class CNNMLPPolicy(nn.Module) では
actions = actions[:, 0]   # アクション。メインアームのactionがラベル
a_hat = self.model(qpos, image, env_state, actions)     # 補助アームのqposとimageが入力x
# 平均二乗誤差
mse = F.mse_loss(actions, a_hat)

loss_dict = dict()
loss_dict['mse'] = mse
loss_dict['loss'] = loss_dict['mse']

# 3 self.model() モデル関数。actions引数の有無で、ラベルを使うtrainかvalかを判定する
"""
qpos: batch, qpos_dim
image: batch, num_cam, channel, height, width
env_state: None
actions: batch, seq, action_dim
"""
~~~


## 1.1 画像データ

~~~python
def get_image(ts, camera_names):
    curr_images = []
    for cam_name in camera_names:
        curr_image = rearrange(ts.observation['images'][cam_name], 'h w c -> c h w')
        curr_images.append(curr_image)
    curr_image = np.stack(curr_images, axis=0)
    curr_image = torch.from_numpy(curr_image / 255.0).float().cuda().unsqueeze(0)
    return curr_image
~~~

## 1.2 qpos

~~~python
def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val):
    ...
    # データセットとDataLoaderを構築し、正規化・構造化する
    train_dataset = EpisodicDataset(train_indices, dataset_dir, camera_names, norm_stats)

# EpisodicDataset関数
qpos = root['/observations/qpos'][start_ts]
qvel = root['/observations/qvel'][start_ts]
image_dict = dict()
action = root['/action'][max(0, start_ts - 1):] # hack, to make timesteps more aligned
action_len = episode_len - max(0, start_ts - 1) # hack, to make timesteps more aligned
~~~



simとrealの両方の学習に対応。

1. データセットを読み込む
2. データセットを前処理する（正規化、ランダムシャッフル、バッチ化、モデルに必要な型への変換）
3. 学習と検証を行う（100エポックごと、最後、および検証損失が最小になった時点で重みを保存）

~~~PYTHON
policy_config = {'lr': args['lr'],
                'num_queries': args['chunk_size'],
                'kl_weight': args['kl_weight'],
                'hidden_dim': args['hidden_dim'],      # 隠れ層の次元
                'dim_feedforward': args['dim_feedforward'],
                'lr_backbone': lr_backbone,
                'backbone': backbone,
                'enc_layers': enc_layers,                 # エンコーダ層数
                'dec_layers': dec_layers,                 # デコーダ層数
                'nheads': nheads,                         # マルチヘッドアテンションのヘッド数
                'camera_names': camera_names,             # カメラ名
                }
config = {
    'num_epochs': num_epochs,                             # エポック数
    'ckpt_dir': ckpt_dir,
    'episode_len': episode_len,                           # エピソード長
    'state_dim': state_dim,                               # 状態の次元
    'lr': args['lr'],                                     # 学習率
    'policy_class': policy_class,   # 上記のパラメータ。モデル種別 CVT CNNMLP
    'onscreen_render': onscreen_render,                   # 画面へのレンダリング
    'policy_config': policy_config,                       # モデルの設定
    'task_name': task_name,                             
    'seed': args['seed'],
    'temporal_agg': args['temporal_agg'],
    'camera_names': camera_names,
    'real_robot': not is_sim
}
~~~






# ACT: Action Chunking with Transformers

### *新規*: [ACTのチューニングのヒント](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/edit?usp=sharing)
要点: ACTポリシーの動作がぎこちない、またはエピソード途中で停止する場合は、学習を長く続ける。損失が横ばいになった後も、成功率や動作の滑らかさが改善することがある。

#### プロジェクトWebサイト: https://tonyzhaozh.github.io/aloha/

このリポジトリには、ACTの実装と2つのシミュレーション環境（Transfer CubeとBimanual Insertion）が含まれる。シミュレーション環境と実機のどちらでもACTの学習と評価を行える。
実機で使用する場合は、[ALOHA](https://github.com/tonyzhaozh/aloha)もインストールする必要がある。

### 更新情報:
シミュレーション環境のスクリプト生成デモと人手デモは[こちら](https://drive.google.com/drive/folders/1gPR03v05S1xiInoVJn7G7VJ9pDCnxq9O?usp=share_link)から取得できる。


### リポジトリ構成
- ``imitate_episodes.py`` ACTの学習と評価
- ``policy.py`` ACTポリシーのアダプター
- ``detr`` DETRをベースに変更したACTのモデル定義
- ``sim_env.py`` 関節空間制御を行うMujoco + DM_Control環境
- ``ee_sim_env.py`` エンドエフェクタ空間制御を行うMujoco + DM_Control環境
- ``scripted_policy.py`` シミュレーション環境用のスクリプトポリシー
- ``constants.py`` ファイル間で共有する定数
- ``utils.py`` データ読み込みやヘルパー関数などのユーティリティ
- ``visualize_episodes.py`` .hdf5データセットから動画を保存


### インストール

    conda create -n aloha python=3.8.10
    conda activate aloha
    pip install torchvision
    pip install torch
    pip install pyquaternion
    pip install pyyaml
    pip install rospkg
    pip install pexpect
    pip install mujoco
    pip install dm_control
    pip install opencv-python
    pip install matplotlib
    pip install einops
    pip install packaging
    pip install h5py
    pip install ipython
    cd act/detr && pip install -e .

### 使用例

新しいターミナルを開いた場合は、次を実行する。

    conda activate aloha
    cd <path to act repo>

### シミュレーション実験

以下の例では ``sim_transfer_cube_scripted`` タスクを使用する。別の選択肢として ``sim_insertion_scripted`` がある。
スクリプトで50エピソード分のデータを生成するには、次を実行する。

    python3 record_sim_episodes.py \
    --task_name sim_transfer_cube_scripted \
    --dataset_dir <data save dir> \
    --num_episodes 50

リアルタイムのレンダリングを表示するには、``--onscreen_render`` フラグを追加する。
収集したエピソードを可視化するには、次を実行する。

    python3 visualize_episodes.py --dataset_dir <data save dir> --episode_idx 0

ACTを学習するには、次を実行する。
    
    # Transfer Cubeタスク
    python3 imitate_episodes.py \
    --task_name sim_transfer_cube_scripted \
    --ckpt_dir <ckpt dir> \
    --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 \
    --num_epochs 2000  --lr 1e-5 \
    --seed 0


ポリシーを評価するには、同じコマンドに ``--eval`` を追加する。検証結果が最良のチェックポイントが読み込まれる。
成功率はTransfer Cubeで約90%、Insertionで約50%になる見込みである。
Temporal ensemblingを有効にするには、``--temporal_agg`` フラグを追加する。
各ロールアウトの動画は ``<ckpt_dir>`` に保存される。
評価中にリアルタイムのレンダリングを表示するには、``--onscreen_render`` も追加できる。

実機データはモデル化が難しい場合があるため、少なくとも5000エポック、または損失が横ばいになった後もそれまでの学習期間の3〜4倍を目安に学習を続ける。
詳しくは[チューニングのヒント](https://docs.google.com/document/d/1FVIZfoALXg_ZkYKaYVh-qOlaXveq5CtvJHXkY25eYhs/edit?usp=sharing)を参照する。

