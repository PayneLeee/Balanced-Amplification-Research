# 旋转工件的端面喷涂｜工艺依据与建模范围

**任务是让喷枪跟着圆心平移，让工件靠自转把端面一圈送到喷枪下。** 如果喷枪追着某个螺栓孔一起转，局部就可能重复受喷，另一侧则可能漏喷。实验检验运动估计如何影响环带的涂层均匀性。

这是参考多种公开设备和工艺构造的模拟工位。下列资料分别支持工位布置、参数量级和沉积模型。没有找到同时公开链速、工件转速、视觉跟随控制、端面环带尺寸和实测膜厚的同一条产线。

## 真实场景

1. **圆盘端面有需要单独防锈的区域。** [欧洲专利局 EP 1275872 B1，第 0018、0022–0023 段及图 3](https://data.epo.org/publication-server/rest/v1.0/publication-dates/20080827/patents/EP1275872NWB1/document.pdf#page=5) 描述旋转制动盘的车轮安装面等部位。机器人移动腕部喷枪，调整喷枪与表面的相对位置、角度和速度来控制防锈膜厚。[中文同族专利 CN1198066C，第 6–7 页](https://patentimages.storage.googleapis.com/be/95/c1/fb18da94a4f7b7/CN1198066C.pdf#page=6) 也给出工艺图。这项实例在固定主轴上以 150–250 rpm 自转，喷距约 10–30 mm，喷枪沿半径移动。它支持选择端面防锈任务，具体参数与本模拟不同。
2. **产线上存在链式输送、旋转夹具和机器人局部喷涂。** [Sprimag 为 SHW 部署的制动盘涂装案例，第 3 页](https://us.sprimag.com/fileadmin/user_upload/sprimagazine/2-2015_Sprimagazine_EN.pdf#page=3) 有上料、链式夹具、自转与转向控制、三台机器人及局部涂装。资料中的相机用于按孔位识别工件型号，没有说明其用于在线估计圆心速度。
3. **连续输送与分度停靠各有对应设备。** [Sprimag 设备目录，第 8–9 页](https://www.sprimag.com/fileadmin/user_upload/Sprimag_OFB_ENG_2012_web.pdf#page=9) 介绍旋转对称件使用主轴夹具，以及连续或分度运行方式。[DECC 对链式主轴涂装的工艺说明](https://www.decc.com/recent-articles/choose-right-coating-application-method-part-one/) 明确指出，工件经过喷枪时可以同时由夹具带动自转。这些实例支持设置连续走件与停靠自转两组，无法据此推断工业机器人必需通过光流跟随。

## 参数从哪里来

| 项目 | 模拟采用 | 公开资料和适用范围 |
|---|---|---|
| 走件速度 | 标称 50 mm/s，即 3 m/min | [Gema 在 Belma 的设备案例，第 2 页](https://eko-bhl.pl/wp-content/uploads/2021/08/CaseStudy-Belma.pdf#page=2) 直接列出输送速度 3 m/min，工件为钣金件，采用粉末涂装。[Kim 等，2023，主轴线机器人涂装，§4.1](https://factory.skku.edu/factory/research.do?articleNo=143075&attachNo=111731&mode=download#page=4) 也列原喷涂速度 3 m/min，但未单独区分喷枪速度和链速。 |
| 工件自转 | 标称 40 rpm，3 秒转两圈 | [Güngör 与 Demirer，2024，图 1 后正文](https://or.niscpr.res.in/index.php/JSIR/article/download/8397/3619/59493#page=3) 实验在约 40 rpm 的转台喷涂轴套试样，涂料为 PTFE 类材料。[Robotic Paint Group 制动盘涂装设备](https://roboticpaint.com/brake-disk-coating-machine/) 分列托盘 0–50 rpm 与旋转单元 0–25 rpm。厂商说明为步进式工位。 |
| 外径 | 120 mm，自定义八孔法兰形试件 | [AXCES 法兰尺寸表，第 1 页，料号 212000120013](https://axces.com/downloads/datasheets/flange-din2573-pn6.pdf?hsLang=en#page=1) 与 [Evenort 尺寸表，DN32 行](https://www.evenort.co.uk/docs/EN1092.pdf#page=2) 均有外径 120 mm 的实例。两表实物有四孔，模拟只参考外径。图像模型的八个外圈孔位于半径 54 mm 处，孔半径 3.15 mm，孔的内缘在评分环带之外。 |
| 喷距与喷幅 | 喷距 150 mm，圆形喷斑约 50 mm | [EXAIR 雾化喷嘴官方目录，PDF 第 8 页、印刷页 71](https://www.exair.com/media/productcms/pdf/AtomizingSprayNozzles3.pdf#page=8) 的 AN8020SS 是内混式窄角圆形喷嘴。示意图的 A 处为 6 英寸喷距，表中气压、液压均为 10 psi 时，A 处宽 2 英寸。换算约 152.4 mm 和 50.8 mm。厂商列举了装配润滑等应用，仅据此给喷幅选取量级。 |
| 喷斑形状 | 各向同性二维高斯，σ = 10.5 mm | [El Helou 等，Mobile Robotic Painting of Texture](https://infoscience.epfl.ch/record/265370/files/ICRA_2019_learning_to_paint.pdf#page=2) 使用二维高斯表示局部沉积，并按喷涂时长和位置累加。该论文支持这种模拟方法。σ 的具体数值由本项目设定。 |

## 怎样理解模拟结果

- **名义喷幅与 95% 质量直径。** 厂商给出名义喷幅，未定义成 95% 质量边界。在本项目的二维高斯模型中，直径 D 内的质量占比为 1 − exp(−D² / (8σ²))。取 σ = 10.5 mm，95% 质量直径为 51.4 mm，直径 50 mm 内约占 94.1%。以“喷距 150 mm，约 50 mm 圆形喷斑”描述模拟尺度即可。
- **评分环带与喷幅。** 33–49 mm 是项目设定的评估半径，带宽 16 mm，小于喷斑直径。喷斑会覆盖带外区域。带内厚度达标的面积占比和落在带内的涂料占比是两个不同指标。前者衡量产品局部覆盖质量，后者衡量材料利用率。
- **膜厚与工艺标准。** 以理想跟踪时评分环带的平均厚度归一为 1。允许误差、转速扰动、夹具偏心、光学误差都是仿真条件。所得比例只描述模拟相对膜厚，缺少对具体材料、喷枪流量、雾化、流挂及干燥的实测标定。不能由此给出实际防腐寿命或产线良品率。
- **运动估计的作用。** 连续走件时，圆心位移和表面自转同时存在。停靠自转时，圆心很少移动，孔位仍持续运动。编码器、轮廓跟踪和刚体拟合是实际工程可考虑的参照。公开案例没有验证 BA 控制器。
