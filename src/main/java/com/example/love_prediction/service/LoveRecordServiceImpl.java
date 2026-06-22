package com.example.love_prediction.service;

import com.example.love_prediction.converter.LoveRecordConverter;
import com.example.love_prediction.dao.LoveRecord;
import com.example.love_prediction.dao.LoveRecordRepository;
import com.example.love_prediction.dto.LoveRecordDTO;
import com.example.love_prediction.util.EncryptUtil;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.util.StringUtils;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

@Service
public class LoveRecordServiceImpl implements LoveRecordService {

    private static final String[] MODEL_FEATURES = {
            "age_gap", "samerace", "attractive_o", "sinsere_o", "intelligence_o", "funny_o",
            "ambitous_o", "shared_interests_o", "attractive_important", "sincere_important",
            "intellicence_important", "funny_important", "ambtition_important",
            "shared_interests_important", "interests_correlate", "like", "guess_prob_liked",
            "weighted_rating"
    };

    private static final double LOGISTIC_INTERCEPT = -10.459892243589;

    private static final double[] LOGISTIC_COEFFICIENTS = {
            -0.058462, -0.078399, 0.283882, 0.006174, 0.104946, 0.242043,
            -0.107502, 0.187854, 0.007572, 0.006257, 0.023707, 0.014611,
            -0.009157, 0.006814, 0.1599, 0.490251, 0.165507, -0.139534
    };

    private static final double[] MODEL_BASELINE = {
            3.0, 0.0, 6.0, 7.0, 7.0, 7.0, 7.0, 6.0, 20.0, 18.18, 20.0, 18.0,
            10.0, 10.26, 0.21, 6.0, 5.0, 6.7
    };

    @Autowired
    private LoveRecordRepository loveRecordRepository;

    @Autowired
    private EncryptUtil encryptUtil;

    @Override
    public LoveRecordDTO getLoveRecordById(long id) {
        LoveRecord loveRecord = loveRecordRepository.findById(id).orElseThrow(RuntimeException::new);
        return LoveRecordConverter.convertLoveRecord(loveRecord);
    }

    @Override
    public Long addNewLoveRecord(LoveRecordDTO loveRecordDTO) {
        List<LoveRecord> loveRecordList = loveRecordRepository.findByPersonA(loveRecordDTO.getPersonA());
        for (LoveRecord loveRecord : loveRecordList) {
            if (loveRecord.getPersonA().equals(loveRecordDTO.getPersonA())
                    && loveRecord.getPersonB().equals(loveRecordDTO.getPersonB())) {
                throw new IllegalStateException(loveRecordDTO.getPersonA() + " 喜欢 "
                        + loveRecordDTO.getPersonB() + " 已经被记录");
            }
        }
        LoveRecord loveRecord = loveRecordRepository.save(LoveRecordConverter.convertLoveRecord(loveRecordDTO));
        return loveRecord.getId();
    }

    @Override
    public void deleteLoveRecordById(long id) {
        loveRecordRepository.findById(id)
                .orElseThrow(() -> new IllegalArgumentException("id 为 " + id + " 的数据不存在"));
        loveRecordRepository.deleteById(id);
    }

    @Override
    @Transactional
    public LoveRecordDTO updateLoveRecordById(long id, String personA, String personB) {
        LoveRecord loveRecordInDB = loveRecordRepository.findById(id)
                .orElseThrow(() -> new IllegalArgumentException("id 为 " + id + " 的数据不存在"));
        if (StringUtils.hasLength(personA)) {
            loveRecordInDB.setPersonA(personA);
        }
        if (StringUtils.hasLength(personB)) {
            loveRecordInDB.setPersonB(personB);
        }
        return LoveRecordConverter.convertLoveRecord(loveRecordRepository.save(loveRecordInDB));
    }

    @Override
    @Transactional
    public void deleteLoveRecordByPersons(String personA, String personB) {
        loveRecordRepository.findByPersonAAndPersonB(personA, personB)
                .orElseThrow(() -> new IllegalArgumentException(personA + " 喜欢 " + personB + " 的数据不存在"));
        loveRecordRepository.deleteByPersonAAndPersonB(personA, personB);
    }

    @Override
    public String processNames(String input) {
        if (input == null || input.trim().isEmpty()) {
            return "输入不能为空，请发送：你的名字 对方的名字";
        }
        String[] parts = input.trim().split("\\s+");
        if (parts.length != 2) {
            return "格式不对哦，请发送：你的名字 对方的名字，中间用空格隔开";
        }
        return processPrediction(parts[0].trim(), parts[1].trim(), null);
    }

    @Override
    public String processPrediction(String nameA, String nameB, Map<String, Object> features) {
        if (!StringUtils.hasLength(nameA) || !StringUtils.hasLength(nameB)) {
            return "两个名字都不能为空，请重新输入。";
        }

        String encryptedNameA = encryptUtil.encrypt(nameA.trim());
        String encryptedNameB = encryptUtil.encrypt(nameB.trim());
        Optional<LoveRecord> reverseRecord = loveRecordRepository.findByPersonAAndPersonB(encryptedNameB, encryptedNameA);
        Optional<LoveRecord> sameRecord = loveRecordRepository.findByPersonAAndPersonB(encryptedNameA, encryptedNameB);

        if (reverseRecord.isPresent()) {
            if (!sameRecord.isPresent()) {
                loveRecordRepository.save(new LoveRecord(encryptedNameA, encryptedNameB));
            }
            return "恭喜！对方也喜欢你，匹配成功。快去表白吧！";
        }

        if (!sameRecord.isPresent()) {
            loveRecordRepository.save(new LoveRecord(encryptedNameA, encryptedNameB));
        }

        Prediction prediction = predict(features);
        return String.format("根据 Speed Dating 数据集模型测算，你向 %s 表白的成功概率约为 %d%%。\n%s",
                nameB.trim(), prediction.percent, prediction.reason);
    }

    @Override
    public String getMostPopularPerson() {
        List<Object[]> result = loveRecordRepository.findMostPopularPerson();
        if (result == null || result.isEmpty()) {
            return "暂无数据，快去发起第一次查询吧。";
        }
        Object[] row = result.get(0);
        String person = encryptUtil.decrypt((String) row[0]);
        Long count = ((Number) row[1]).longValue();
        return String.format("当前最受欢迎的人：%s（被查询 %d 次）", person, count);
    }

    private Prediction predict(Map<String, Object> input) {
        double[] x = toModelFeatures(input);
        double score = LOGISTIC_INTERCEPT;
        for (int i = 0; i < LOGISTIC_COEFFICIENTS.length; i++) {
            score += LOGISTIC_COEFFICIENTS[i] * x[i];
        }

        double probability = sigmoid(score);
        int percent = (int) Math.round(probability * 100);
        percent = Math.max(1, Math.min(99, percent));
        return new Prediction(percent, buildReason(percent, x, buildModelSignals(x)));
    }

    private double[] toModelFeatures(Map<String, Object> input) {
        double age = number(input, "age", 26.0);
        double targetAge = number(input, "targetAge", 26.0);
        double attractive = number(input, "attractive", 6.0);
        double sincere = number(input, "sincere", 7.0);
        double intelligence = number(input, "intelligence", 7.0);
        double funny = number(input, "funny", 7.0);
        double ambition = number(input, "ambition", 7.0);
        double sharedInterests = number(input, "sharedInterests", 6.0);
        double attractiveImportant = number(input, "attractiveImportant", 20.0);
        double sincereImportant = number(input, "sincereImportant", 18.18);
        double intelligenceImportant = number(input, "intelligenceImportant", 20.0);
        double funnyImportant = number(input, "funnyImportant", 18.0);
        double ambitionImportant = number(input, "ambitionImportant", 10.0);
        double sharedInterestsImportant = number(input, "sharedInterestsImportant", 10.64);
        double interestsCorrelate = number(input, "interestsCorrelate", 0.21);
        double like = number(input, "like", 6.0);
        double guessProbLiked = number(input, "guessProbLiked", 5.0);
        double sameRace = number(input, "sameRace", 0.0);

        double[] scores = {attractive, sincere, intelligence, funny, ambition, sharedInterests};
        double[] weights = {
                attractiveImportant, sincereImportant, intelligenceImportant,
                funnyImportant, ambitionImportant, sharedInterestsImportant
        };
        double weightedSum = 0.0;
        double weightSum = 0.0;
        for (int i = 0; i < scores.length; i++) {
            weightedSum += scores[i] * weights[i];
            weightSum += weights[i];
        }
        double weightedRating = weightedSum / Math.max(weightSum, 1.0);

        return new double[] {
                Math.abs(age - targetAge), clamp(sameRace, 0, 1), attractive, sincere, intelligence, funny,
                ambition, sharedInterests, attractiveImportant, sincereImportant, intelligenceImportant,
                funnyImportant, ambitionImportant, sharedInterestsImportant, interestsCorrelate, like,
                guessProbLiked, weightedRating
        };
    }

    private double number(Map<String, Object> input, String key, double defaultValue) {
        if (input == null || !input.containsKey(key) || input.get(key) == null) {
            return defaultValue;
        }
        Object value = input.get(key);
        if (value instanceof Number) {
            return ((Number) value).doubleValue();
        }
        try {
            return Double.parseDouble(String.valueOf(value));
        } catch (NumberFormatException ex) {
            return defaultValue;
        }
    }

    private double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    private double sigmoid(double value) {
        if (value >= 0) {
            double z = Math.exp(-value);
            return 1.0 / (1.0 + z);
        }
        double z = Math.exp(value);
        return z / (1.0 + z);
    }

    private List<String> buildModelSignals(double[] x) {
        List<String> signals = new ArrayList<>();
        addSignal(signals, "guess_prob_liked", x, 16);
        addSignal(signals, "funny_o", x, 5);
        addSignal(signals, "attractive_o", x, 2);
        addSignal(signals, "shared_interests_o", x, 7);
        addSignal(signals, "interests_correlate", x, 14);
        addSignal(signals, "like", x, 15);
        addSignal(signals, "age_gap", x, 0);
        return signals;
    }

    private void addSignal(List<String> signals, String feature, double[] x, int index) {
        double value = x[index];
        double baseline = MODEL_BASELINE[index];
        double contribution = (value - baseline) * LOGISTIC_COEFFICIENTS[index];
        if (Math.abs(contribution) < 0.05) {
            signals.add(String.format("「%s」当前为 %.2f，接近训练样本的典型水平 %.2f，对本次结果影响不大",
                    featureLabel(feature), value, baseline));
        } else if (contribution > 0) {
            signals.add(String.format("「%s」当前为 %.2f，相比典型水平 %.2f 更有利，因此拉高了本次概率",
                    featureLabel(feature), value, baseline));
        } else {
            signals.add(String.format("「%s」当前为 %.2f，相比典型水平 %.2f 更保守，因此拉低了本次概率",
                    featureLabel(feature), value, baseline));
        }
    }

    private String buildReason(int percent, double[] features, List<String> pathRules) {
        String advice;
        if (percent >= 70) {
            advice = "模型认为信号很积极，可以认真推进。";
        } else if (percent >= 45) {
            advice = "模型认为有机会，但还需要更多互动来确认。";
        } else {
            advice = "模型认为当前把握偏低，建议先增加了解和共同话题。";
        }
        List<String> factors = buildFactorReasons(features);
        StringBuilder reason = new StringBuilder(advice);
        reason.append("\n\n系统会根据你的输入生成模型特征，并参考 Speed Dating 数据集中相似互动记录的匹配情况，估计继续发展的可能性。");
        if (!factors.isEmpty()) {
            reason.append("\n\n输入摘要：\n").append(numberedLines(factors));
        }
        if (!pathRules.isEmpty()) {
            reason.append("\n\n主要影响信号：\n").append(numberedLines(pathRules));
            reason.append("\n\n结果说明：该概率基于公开速配实验数据估计，只适合作为课程项目中的参考结果，不代表真实关系中的确定结论。");
        }
        return reason.toString();
    }

    private String numberedLines(List<String> items) {
        StringBuilder builder = new StringBuilder();
        for (int i = 0; i < items.size(); i++) {
            if (i > 0) {
                builder.append("\n");
            }
            builder.append(i + 1).append(". ").append(items.get(i));
        }
        return builder.toString();
    }

    private List<String> buildFactorReasons(double[] x) {
        List<String> factors = new ArrayList<>();
        double ageGap = x[0];
        double sameRace = x[1];
        double attractive = x[2];
        double sincere = x[3];
        double intelligence = x[4];
        double funny = x[5];
        double ambition = x[6];
        double sharedInterests = x[7];
        double attractiveImportant = x[8];
        double sincereImportant = x[9];
        double intelligenceImportant = x[10];
        double funnyImportant = x[11];
        double ambitionImportant = x[12];
        double sharedInterestsImportant = x[13];
        double interestsCorrelate = x[14];
        double like = x[15];
        double guessProbLiked = x[16];
        double weightedRating = x[17];

        factors.add(String.format("综合评分 %.1f：由吸引力 %.1f、真诚度 %.1f、聪明程度 %.1f、幽默感 %.1f、上进心 %.1f、共同兴趣 %.1f 按偏好权重加权得到，六个评分和六个权重都会参与计算",
                weightedRating, attractive, sincere, intelligence, funny, ambition, sharedInterests));
        factors.add(String.format("综合评价：%s", 
                level(weightedRating, 7.0, 5.5, "整体吸引力较强", "整体评价中等", "整体评价偏保守")));
        factors.add(String.format("共同兴趣评分为 %.1f，%s", sharedInterests,
                level(sharedInterests, 7.0, 5.0, "互动话题基础较好", "仍有一定共同话题", "共同话题基础偏弱")));
        factors.add(String.format("兴趣相似性为 %.2f，%s", interestsCorrelate,
                level(interestsCorrelate, 0.30, 0.00, "兴趣结构比较接近", "兴趣相似度一般", "兴趣差异较明显")));
        factors.add(String.format("你判断对方喜欢你的可能性为 %.1f，%s", guessProbLiked,
                level(guessProbLiked, 7.0, 5.0, "对方反馈信号较积极", "对方反馈信号还不确定", "对方反馈信号偏弱")));

        if (ageGap <= 3.0) {
            factors.add(String.format("年龄差 %.0f 岁，年龄匹配度较高", ageGap));
        } else if (ageGap >= 8.0) {
            factors.add(String.format("年龄差 %.0f 岁，可能带来生活阶段差异", ageGap));
        }

        if (sameRace >= 0.5) {
            factors.add("文化背景相近，沟通成本可能更低");
        }
        if (like >= 7.0) {
            factors.add(String.format("互动氛围/整体相处感觉为 %.1f，当前互动体验较积极", like));
        }
        if (attractive >= 7.0 && funny >= 7.0) {
            factors.add("吸引力和幽默感评分都较高，初始好感基础较好");
        }
        factors.add(String.format("你的偏好权重也会改变综合评分：吸引力 %.0f、真诚 %.0f、聪明 %.0f、幽默 %.0f、上进心 %.0f、共同兴趣 %.0f；权重越高，对综合评分影响越大",
                attractiveImportant, sincereImportant, intelligenceImportant, funnyImportant,
                ambitionImportant, sharedInterestsImportant));
        return factors;
    }

    private String featureLabel(String feature) {
        if ("age_gap".equals(feature)) {
            return "年龄差";
        }
        if ("samerace".equals(feature)) {
            return "文化背景是否相近";
        }
        if ("attractive_o".equals(feature)) {
            return "吸引力评分";
        }
        if ("sinsere_o".equals(feature)) {
            return "真诚度评分";
        }
        if ("intelligence_o".equals(feature)) {
            return "聪明程度评分";
        }
        if ("funny_o".equals(feature)) {
            return "幽默感评分";
        }
        if ("ambitous_o".equals(feature)) {
            return "上进心评分";
        }
        if ("shared_interests_o".equals(feature)) {
            return "共同兴趣评分";
        }
        if ("attractive_important".equals(feature)) {
            return "你对吸引力的重视程度";
        }
        if ("sincere_important".equals(feature)) {
            return "你对真诚的重视程度";
        }
        if ("intellicence_important".equals(feature)) {
            return "你对聪明程度的重视程度";
        }
        if ("funny_important".equals(feature)) {
            return "你对幽默感的重视程度";
        }
        if ("ambtition_important".equals(feature)) {
            return "你对上进心的重视程度";
        }
        if ("shared_interests_important".equals(feature)) {
            return "你对共同兴趣的重视程度";
        }
        if ("interests_correlate".equals(feature)) {
            return "兴趣相似性";
        }
        if ("like".equals(feature)) {
            return "互动氛围/整体相处感觉";
        }
        if ("guess_prob_liked".equals(feature)) {
            return "你判断对方喜欢你的可能性";
        }
        if ("weighted_rating".equals(feature)) {
            return "偏好加权后的综合评分";
        }
        return feature;
    }

    private String level(double value, double high, double middle, String highText, String middleText, String lowText) {
        if (value >= high) {
            return highText;
        }
        if (value >= middle) {
            return middleText;
        }
        return lowText;
    }

    private static class Prediction {
        private final int percent;
        private final String reason;

        private Prediction(int percent, String reason) {
            this.percent = percent;
            this.reason = reason;
        }
    }
}
