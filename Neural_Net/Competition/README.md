# Competition 폴더

교수님 안내: **`Neural_net\Competition` 폴더에서 실행되도록 코드 작성.**
이 폴더는 그 위치를 그대로 재현한 곳입니다.

## 들어갈 파일
| 파일 | 누가 | 상태 |
|---|---|---|
| `Competition_Code_NeuralNet.py` | 교수님 배포 (accuracy 계산 코드) | ⏳ 배포되면 `applelog` 가 추가 |
| `test_data.pkl` | 교수님 배포 (예시 데이터 200개) | ⏳ 배포되면 `applelog` 가 추가 |
| `fashion_mnist_test_sample_selection.py` | 교수님 배포 (참고용) | ⏳ |
| `network_TeamN.pkl` | **우리 팀** 최종 모델 (`MultiLayerNetExtend` 객체) | ⏳ 11/30 목표 |

## 제출 기준 (안내 PDF가 평가 기준)
- 제출하는 것은 **`network_TeamN.pkl` 파일 하나**뿐. 교수님 컴퓨터의 `Neural_net\Competition` 폴더에서 교수님 코드(`Competition_Code_NeuralNet.py`)가 이 파일을 불러 200장 accuracy를 잰다.
- 그래서 학습·실험 코드의 경로는 우리 편한 대로 해도 되지만, **pkl은 교수님 폴더 구조에서 그대로 열려야** 한다.

## 제출 전 체크
- [ ] 모델은 `from common.multi_layer_net_extend import MultiLayerNetExtend` 로 만든 객체 (클래스를 다른 파일에 복사해서 쓰지 않기 → 교수님 PC의 `신경망/common` 으로 열림)
- [ ] 교재 `common/` 코드를 수정하지 않았음 (교수님 PC에는 원본 `common/` 이 있음)
- [ ] 학습 때 입력 형식(0~1 정규화 여부, 784 펼침)이 `test_data.pkl` 형식과 같음 (pkl만 제출하므로 전처리를 따로 보낼 수 없음)
- [ ] 교수님 폴더 구조를 재현한 곳(`신경망/common` + `신경망/Neural_Net/Competition/`)에 **교수님 코드 + test_data.pkl + 우리 pkl만** 두고 `python Competition_Code_NeuralNet.py` 실행 시 에러 없이 accuracy 출력
- [ ] 파일명 `network_Team{팀번호}.pkl` 맞는지 확인
- [ ] test 데이터로 학습하지 않은 모델인지 확인
- [ ] 제출 방법 확인 (안내문 2쪽은 이메일, 부록은 15주 게시판으로 적혀 있음)
