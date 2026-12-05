import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Random;

import weka.classifiers.AbstractClassifier;
import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.rules.ZeroR;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.SerializationHelper;
import weka.core.converters.ConverterUtils.DataSource;

/**
 * Classification runner: 10-fold cross-validation, timing, a saved model named after the method, optional test file.
 *
 * Usage:
 *   WekaClassifierRunner --method DECISIONTREE|NAIVEBAYES|RANDOMFOREST|BASELINE --train <file> --out <dir>
 *                        [--test <file>] [--folds 10] [--seed 42] [--class <attribute>] [--positive <value>] [--label <text>]
 *
 * Files may be ARFF or CSV (Weka's DataSource picks the loader by extension); paths may be absolute or relative.
 * The class attribute is the last one unless --class is given.
 *
 * Outputs in --out:
 *   <METHOD>.model             the classifier fitted on the whole training file (Weka binary serialization)
 *   <METHOD>_<label>_report.txt  Weka's summary, per-class details and confusion matrix (CV, and test if given)
 *   metrics.csv                one row per evaluation (appended), with build and prediction times
 *   <METHOD>_<label>_test_predictions.csv  per-instance test predictions, if --test is given
 *
 * Cross-validation reproduces Evaluation.crossValidateModel (randomize with the seed, stratify, trainCV/testCV), but
 * runs the folds explicitly so model building and prediction can be timed separately.
 */
public class WekaClassifierRunner {
    static Classifier make(String method, int seed) {
        switch (method) {
            case "DECISIONTREE": {
                J48 tree = new J48();  // C4.5, Weka defaults: confidence 0.25, min 2 instances per leaf
                return tree;
            }
            case "NAIVEBAYES": {
                NaiveBayes bayes = new NaiveBayes();
                bayes.setUseSupervisedDiscretization(true);  // features are strongly skewed, not Gaussian
                return bayes;
            }
            case "RANDOMFOREST": {
                RandomForest forest = new RandomForest();  // 100 trees, Weka defaults
                forest.setSeed(seed);
                forest.setNumExecutionSlots(1);  // single thread, so times are comparable with the other methods
                return forest;
            }
            case "BASELINE":
                return new ZeroR();  // always predicts the majority class of the training data
            default:
                throw new IllegalArgumentException("Unknown method " + method + ". Use DECISIONTREE, NAIVEBAYES, RANDOMFOREST or BASELINE.");
        }
    }

    static Map<String, String> parse(String[] args) {
        Map<String, String> options = new LinkedHashMap<>();
        for (int i = 0; i < args.length; i += 2) {
            if (!args[i].startsWith("--") || i + 1 >= args.length) throw new IllegalArgumentException("Expected --name value pairs, got " + args[i]);
            options.put(args[i].substring(2), args[i + 1]);
        }
        for (String required : new String[]{"method", "train", "out"})
            if (!options.containsKey(required)) throw new IllegalArgumentException("Missing --" + required);
        return options;
    }

    static Instances load(String file, String className) throws Exception {
        Path path = Paths.get(file).toAbsolutePath().normalize();
        if (!Files.isRegularFile(path)) throw new IllegalArgumentException("No such file: " + path);
        Instances data = DataSource.read(path.toString());
        if (className == null) data.setClassIndex(data.numAttributes() - 1);
        else {
            if (data.attribute(className) == null) throw new IllegalArgumentException("No attribute " + className + " in " + path);
            data.setClassIndex(data.attribute(className).index());
        }
        if (!data.classAttribute().isNominal()) throw new IllegalArgumentException("The class attribute must be nominal.");
        return data;
    }

    static int positiveIndex(Instances data, String positive) {
        if (positive == null) return data.classAttribute().numValues() - 1;
        int index = data.classAttribute().indexOfValue(positive);
        if (index < 0) throw new IllegalArgumentException("Class has no value " + positive);
        return index;
    }

    static void appendMetrics(Path out, String label, String method, String phase, Instances data, Evaluation eval, int positive,
                              int folds, double buildMs, double predictMs, String trainFile, String testFile) throws Exception {
        Path file = out.resolve("metrics.csv");
        boolean header = !Files.exists(file);
        double[][] cm = eval.confusionMatrix();
        int negative = 1 - positive;
        try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(file, StandardCharsets.UTF_8, StandardOpenOption.CREATE, StandardOpenOption.APPEND))) {
            if (header) w.println("label,method,phase,folds,instances,positive_class,accuracy,precision,recall,f1,weighted_f1,auc,kappa,"
                    + "tp,fp,fn,tn,build_ms,predict_ms,train_file,test_file,weka_version");
            w.printf(Locale.US, "%s,%s,%s,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%d,%d,%d,%d,%.3f,%.3f,%s,%s,%s%n",
                    label, method, phase, folds, (int) eval.numInstances(), data.classAttribute().value(positive),
                    eval.pctCorrect() / 100, eval.precision(positive), eval.recall(positive), eval.fMeasure(positive),
                    eval.weightedFMeasure(), eval.areaUnderROC(positive), eval.kappa(),
                    (int) cm[positive][positive], (int) cm[negative][positive], (int) cm[positive][negative], (int) cm[negative][negative],
                    buildMs, predictMs, trainFile, testFile == null ? "" : testFile, weka.core.Version.VERSION);
        }
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.US);
        Map<String, String> o = parse(args);
        String method = o.get("method").toUpperCase(Locale.ROOT);
        int folds = Integer.parseInt(o.getOrDefault("folds", "10"));
        int seed = Integer.parseInt(o.getOrDefault("seed", "42"));
        String label = o.getOrDefault("label", "run");
        Path out = Paths.get(o.get("out")).toAbsolutePath().normalize();
        Files.createDirectories(out);

        Instances train = load(o.get("train"), o.get("class"));
        if (train.classAttribute().numValues() != 2) throw new IllegalArgumentException("This runner reports binary metrics; the class needs two values.");
        int positive = positiveIndex(train, o.get("positive"));
        make(method, seed);  // fail fast on an unknown method

        StringBuilder report = new StringBuilder();
        report.append("Method: ").append(method).append(" (").append(make(method, seed).getClass().getName()).append(")\n");
        report.append("Options: ").append(String.join(" ", ((AbstractClassifier) make(method, seed)).getOptions())).append("\n");
        report.append("Train: ").append(Paths.get(o.get("train")).toAbsolutePath().normalize()).append(" (")
              .append(train.numInstances()).append(" instances, ").append(train.numAttributes() - 1).append(" features)\n\n");

        // Cross-validation, as Evaluation.crossValidateModel does it, with build and prediction timed per fold.
        Random random = new Random(seed);
        Instances shuffled = new Instances(train);
        shuffled.randomize(random);
        shuffled.stratify(folds);
        Evaluation cv = new Evaluation(shuffled);
        double cvBuildMs = 0, cvPredictMs = 0;
        for (int fold = 0; fold < folds; fold++) {
            Instances fit = shuffled.trainCV(folds, fold, random);
            Instances held = shuffled.testCV(folds, fold);
            cv.setPriors(fit);
            Classifier model = make(method, seed);
            long start = System.nanoTime();
            model.buildClassifier(fit);
            cvBuildMs += (System.nanoTime() - start) / 1e6;
            start = System.nanoTime();
            cv.evaluateModel(model, held);
            cvPredictMs += (System.nanoTime() - start) / 1e6;
        }
        appendMetrics(out, label, method, "cv" + folds, train, cv, positive, folds, cvBuildMs / folds, cvPredictMs / folds, o.get("train"), null);
        report.append(cv.toSummaryString("=== " + folds + "-fold cross-validation (seed " + seed + ") ===", false));
        report.append(cv.toClassDetailsString()).append(cv.toMatrixString()).append('\n');
        report.append(String.format(Locale.US, "Mean per fold: build %.1f ms, predict %.1f ms%n%n", cvBuildMs / folds, cvPredictMs / folds));

        // Final model on the whole training file, saved under the method's name.
        Classifier model = make(method, seed);
        long start = System.nanoTime();
        model.buildClassifier(train);
        double buildMs = (System.nanoTime() - start) / 1e6;
        Path modelFile = out.resolve(method + ".model");
        SerializationHelper.write(modelFile.toString(), model);
        report.append(String.format(Locale.US, "Full training fit: %.1f ms, saved to %s%n%n", buildMs, modelFile));
        if (method.equals("DECISIONTREE")) report.append(model).append('\n');

        if (o.containsKey("test")) {
            Instances test = load(o.get("test"), o.get("class"));
            String mismatch = train.equalHeadersMsg(test);
            if (mismatch != null) throw new IllegalArgumentException("Train and test files have different attributes: " + mismatch);
            Evaluation eval = new Evaluation(train);
            double[] predicted = new double[test.numInstances()];
            start = System.nanoTime();
            for (int i = 0; i < test.numInstances(); i++) predicted[i] = eval.evaluateModelOnceAndRecordPrediction(model, test.instance(i));
            double predictMs = (System.nanoTime() - start) / 1e6;
            Path predictions = out.resolve(method + "_" + label + "_test_predictions.csv");
            try (PrintWriter w = new PrintWriter(Files.newBufferedWriter(predictions, StandardCharsets.UTF_8))) {
                w.println("row,actual,predicted,p_" + train.classAttribute().value(positive));
                for (int i = 0; i < test.numInstances(); i++) {
                    double[] dist = model.distributionForInstance(test.instance(i));
                    String actual = test.instance(i).classIsMissing() ? "?" : test.classAttribute().value((int) test.instance(i).classValue());
                    w.printf(Locale.US, "%d,%s,%s,%.6f%n", i, actual, train.classAttribute().value((int) predicted[i]), dist[positive]);
                }
            }
            boolean labelled = false;
            for (int i = 0; i < test.numInstances(); i++) if (!test.instance(i).classIsMissing()) { labelled = true; break; }
            if (labelled) {
                appendMetrics(out, label, method, "test", train, eval, positive, 0, buildMs, predictMs, o.get("train"), o.get("test"));
                report.append(eval.toSummaryString("=== Test file: " + Paths.get(o.get("test")).toAbsolutePath().normalize() + " ===", false));
                report.append(eval.toClassDetailsString()).append(eval.toMatrixString());
            } else report.append("Test file has no class values; predictions only.\n");
            report.append(String.format(Locale.US, "Test prediction: %.1f ms for %d instances%n", predictMs, test.numInstances()));
        }
        Files.writeString(out.resolve(method + "_" + label + "_report.txt"), report.toString(), StandardCharsets.UTF_8);
        System.out.printf(Locale.US, "%s %s: CV accuracy %.4f, F1(%s) %.4f, AUC %.4f; build %.1f ms; model %s%n", label, method,
                cv.pctCorrect() / 100, train.classAttribute().value(positive), cv.fMeasure(positive), cv.areaUnderROC(positive), buildMs, modelFile);
    }
}
