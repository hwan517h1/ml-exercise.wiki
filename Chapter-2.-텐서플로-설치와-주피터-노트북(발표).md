## **딥러닝(TensorFlow) 스터디**
(골빈해커의 3분 딥러닝 텐서플로맛, 가장 쉬운 딥러닝 입문교실 참고)
#

## **01. 딥러닝과 텐서플로의 만남**

### **용어 정리**

#### 인공지능(Artificial Intelligence)
- 규칙 기반, 오토마톤
- 지식 기반(DB 이용), 전문가 시스템(예시: 딥 블루) 
- 머신러닝(Machine Learning) = 기계 학습: 데이터(입력)와 러닝 모델(함수)
    - 학습 방식
        - 지도 학습: 데이터에 대한 정답을 주고 학습시킴
        - 비지도 학습: 미지의 데이터로 학습시킴, 전처리로 사용되기도 함
        - 강화 학습: 데이터에 대한 정답을 주지 않고 보상을 통해 강화시킴
    - 구현 방식
        - 인공신경망(Artificial Neural Network): 머신러닝에서 사용되는 알고리즘의 일종
            - 계층형 신경망(입력 → 입력층 → 중간층 → 출력층 → 출력)
                - 심층 신경망(Deep Neural Network) ➜ 딥러닝
                    - 중간층이 두꺼워짐(4층 이상)
                    - RNN, CNN, Autoencoder, GAN 등

#### 머신러닝 라이브러리
- Torch, Caffe, TensorFlow 등
- 텐서플로(TensorFlow)
    - 구글이 C++로 만듦
    - Python, Java, Go 등 다양한 언어를 지원함
    - Python을 최우선으로 지원함, 대다수 편의 기능이 Python 라이브러리로만 구현되어 있음
#

## **02. 텐서플로 설치와 주피터 노트북**

#### 방법 1
    (0. 가상환경 설치)
        1. Python 3.6 설치(pip 툴만 포함)
            2. 텐서플로 설치
            2. CUDA 툴킷과 GPU 가속을 지원하는 텐서플로 설치
                3. numpy, matplotlib, pillow, scipy, yaml, h5py 등 필요한 라이브러리 설치
                    4. Keras(딥러닝 프레임워크의 일종) 설치
                        5. 주피터 노트북(웹브라우저 프로그램) 설치

```
# pyenv를 통한 Python 가상환경 관리 예시
$ pyenv versions
      system
    * 3.6.8 (set by /Users/user/.pyenv/version)
      3.6.8/envs/deeplearning
      deeplearning

# 가상환경 중 deeplearning 실행
$ pyenv activate deeplearning 

# deeplearning 내 설치된 라이브러리 확인
$ pip list
Package    Version
---------- -------
pip        18.1   
setuptools 40.6.2 

# deeplearning 내 TensorFlow 설치
(deeplearning) $pip install tensorflow

# TensorFlow 설치 확인
(deeplearning) $ python
>>> import tensorflow as tf
>>> hello = tf.constant("Hello, TensorFlow!")
>>> sess = tf.Session()
>>> print(sess.run(hello))
b'Hello, TensorFlow!' # 성공
>>> exit()

# deeplearning 내 Keras 설치
(deeplearning) $ pip install keras

# Keras 설치 확인
(deeplearning) $ python
>>> import keras as ks
Using TensorFlow backend.
>>> model = ks.models.Sequential() # 성공
>>> exit()

# deeplearning 내 Jupyter 설치
(deeplearning) $ pip install jupyter

# Jupyter 설치 확인
(deeplearning) $ mkdir Keras
(deeplearning) $ cd Keras
(deeplearning) $ jupyter notebook # 웹브라우저 구동 시 성공

# deeplearning 실행 종료
$ pyenv deactivate
```

#### 방법 2
    (0. 가상환경 설치)
        1. 아나콘다 3.6 설치(pip 툴 외 수학과 과학과 관련이 있는 각종 라이브러리들을 포함)
            2. 텐서플로 설치
            2. CUDA 툴킷과 GPU 가속을 지원하는 텐서플로 설치
                3. Keras(딥러닝 프레임워크) 설치
                    4. 주피터 노트북(웹브라우저 프로그램) 설치
#

## **보충. Classification**

- 기존 데이터를 학습하여 얻은 특정 기준을 경계로 삼아 집단을 나눈다.
- 새롭게 입력 받은 데이터가 어느 집단에 속할지 예측한다.
- 기준은 평면 상에서 선형으로 표현될 수도 있고, 비선형으로 표현될 수도 있다.
- 기준을 판별 함수(Decision Function)라 부른다.

![default](https://user-images.githubusercontent.com/37106318/53215514-53c52700-3694-11e9-9616-cd42c1cd374a.png)

#### Linear Classification

- 데이터는 하나의 집단에만 속하게 된다.
- 집단은 기준을 경계로 상호 배타적이므로 부분적으로 포함되는 경우는 없다.
- 2차원은 직선, 3차원은 평면, 4차원 이상은 초평면(Hyperlane)을 그어 데이터를 분류한다.

#### Non-linear Classification
- 실제 데이터가 직선적으로 분류 가능한 경우는 드물다.
- 입력할 데이터를 선형 분류가 가능하도록 가공할 수 있다.
- 비선형적 기준을 국소적 수준에서 선형적 기준으로 바꾸어 다룰 수 있다.
- 활성화 함수와 합성하는 방식으로 비선형적 기준을 찾을 수 있다.  
#
