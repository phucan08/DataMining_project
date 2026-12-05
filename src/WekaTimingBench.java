import java.io.PrintWriter;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryPoolMXBean;
import java.lang.management.MemoryType;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

import weka.associations.Apriori;
import weka.associations.AssociationRule;
import weka.associations.FPGrowth;
import weka.core.Instances;

/**
 * B5 timing and memory benchmark (analysis only; does not replace WekaExperimentBridge).
 *
 * One fit per JVM, like the project's own runs. Each fit is configured exactly as WekaExperimentBridge.mine and uses
 * WekaExperimentBridge.binaryData for the same input table. Then:
 *   total_ms       Weka buildAssociations (itemset mining + rule generation), as the project reports it
 *   generation_ms  rule generation alone, re-run on the itemsets Weka just stored
 *                  (FP-Growth: public generateRulesBruteForce; Apriori: its findRulesQuickly step)
 *   mining_ms      total_ms - generation_ms
 * The re-generated rule count must equal Weka's, otherwise the run is rejected.
 * Memory (JVM heap, so it excludes JVM code/metaspace):
 *   peak_heap_mb      sum of heap-pool peaks during the fit, pools reset after a GC just before it. Includes garbage
 *                     not yet collected, so it depends on the collector and -Xmx; run with -XX:+UseSerialGC and fixed -Xmx.
 *   retained_heap_mb  heap still in use after a full GC with the model alive, minus the same figure before the fit:
 *                     what the fitted model (itemsets, rules, Weka's internal tables) actually holds.
 *
 * Usage: WekaTimingBench <apriori|fpgrowth> <codes> <transactions> <support> <maxItems|-1> <out.csv> <label>
 */
public class WekaTimingBench {
    static Object keepAlive;  // holds the fitted model across the post-fit GC

    static long usedAfterGc() {
        for (int i = 0; i < 3; i++) System.gc();
        return ManagementFactory.getMemoryMXBean().getHeapMemoryUsage().getUsed();
    }

    static class TimedFPGrowth extends FPGrowth {
        List<AssociationRule> regenerate() {
            int upper = (int) Math.ceil(m_upperBoundMinSupport * m_numInstances);
            int lower = (int) Math.ceil(m_lowerBoundMinSupport * m_numInstances);
            return generateRulesBruteForce(m_largeItemSets, m_metric, m_metricThreshold, upper, lower, m_numInstances);
        }
        int itemsets() { return m_largeItemSets.size(); }
        int maxLength() {
            int longest = 0;
            for (int i = 0; i < m_largeItemSets.size(); i++) longest = Math.max(longest, m_largeItemSets.getItemSet(i).getItems().size());
            return longest;
        }
    }

    static class TimedApriori extends Apriori {
        @SuppressWarnings("unchecked")
        int regenerate() throws Exception {
            m_allTheRules = new ArrayList[6];  // premises, consequences, confidence, lift, leverage, conviction
            for (int i = 0; i < 6; i++) m_allTheRules[i] = new ArrayList<>();
            Method step = Apriori.class.getDeclaredMethod("findRulesQuickly");
            step.setAccessible(true);
            step.invoke(this);
            return m_allTheRules[0].size();
        }
        int itemsets() { int n = 0; for (ArrayList<Object> level : m_Ls) n += level.size(); return n; }
        int maxLength() { return m_Ls.size(); }
    }

    static void resetPeaks() {
        System.gc();
        for (MemoryPoolMXBean pool : ManagementFactory.getMemoryPoolMXBeans()) if (pool.getType() == MemoryType.HEAP) pool.resetPeakUsage();
    }

    static long peakHeap() {
        long sum = 0;
        for (MemoryPoolMXBean pool : ManagementFactory.getMemoryPoolMXBeans()) if (pool.getType() == MemoryType.HEAP) sum += pool.getPeakUsage().getUsed();
        return sum;
    }

    public static void main(String[] args) throws Exception {
        String algorithm = args[0];
        List<String> codes = Files.readAllLines(Paths.get(args[1]), StandardCharsets.UTF_8);
        long loadStart = System.nanoTime();
        List<int[]> rows = WekaExperimentBridge.transactions(Paths.get(args[2]));
        double support = Double.parseDouble(args[3]);
        int maxItems = Integer.parseInt(args[4]);
        int required = Math.max(1, (int) Math.ceil(support * rows.size() - 1e-10));
        Instances data = WekaExperimentBridge.binaryData(codes, rows, required);
        double loadMs = (System.nanoTime() - loadStart) / 1e6;
        double effective = (required - 0.25) / rows.size();

        long before = usedAfterGc();
        resetPeaks();
        long baseline = peakHeap();
        int rules, regenerated, itemsets, maxLength;
        double totalMs, generationMs;
        if (algorithm.equals("apriori")) {
            TimedApriori model = new TimedApriori();
            keepAlive = model;
            model.setTreatZeroAsMissing(true);
            model.setRemoveAllMissingCols(false);
            model.setUpperBoundMinSupport(1.0);
            model.setLowerBoundMinSupport(effective);
            model.setDelta(1.0);
            model.setMinMetric(0.0);
            model.setNumRules(1000000);
            long start = System.nanoTime();
            model.buildAssociations(new Instances(data));
            totalMs = (System.nanoTime() - start) / 1e6;
            rules = model.getAssociationRules().getRules().size();
            if (rules >= 1000000) throw new IllegalStateException("Apriori rule cap reached.");
            itemsets = model.itemsets(); maxLength = model.maxLength();
            long genStart = System.nanoTime();
            regenerated = model.regenerate();
            generationMs = (System.nanoTime() - genStart) / 1e6;
        } else {
            TimedFPGrowth model = new TimedFPGrowth();
            keepAlive = model;
            model.setPositiveIndex(2);
            model.setUpperBoundMinSupport(1.0);
            model.setLowerBoundMinSupport(effective);
            model.setFindAllRulesForSupportLevel(true);
            model.setNumRulesToFind(1000000);
            model.setMinMetric(0.0);
            model.setMaxNumberOfItems(maxItems);
            long start = System.nanoTime();
            model.buildAssociations(new Instances(data));
            totalMs = (System.nanoTime() - start) / 1e6;
            rules = model.getAssociationRules().getRules().size();
            itemsets = model.itemsets(); maxLength = model.maxLength();
            long genStart = System.nanoTime();
            regenerated = model.regenerate().size();
            generationMs = (System.nanoTime() - genStart) / 1e6;
        }
        long peak = peakHeap();
        long retained = usedAfterGc() - before;
        if (keepAlive == null) throw new IllegalStateException("model released early");
        if (regenerated != rules) throw new IllegalStateException("Re-generated " + regenerated + " rules, Weka produced " + rules);

        Path out = Paths.get(args[5]);
        boolean header = !Files.exists(out);
        try (PrintWriter writer = new PrintWriter(Files.newBufferedWriter(out, StandardCharsets.UTF_8,
                StandardOpenOption.CREATE, StandardOpenOption.APPEND))) {
            if (header) writer.println("label,algorithm,n_transactions,requested_support,minimum_count,max_items,frequent_columns,"
                    + "load_ms,total_ms,generation_ms,mining_ms,frequent_itemsets,max_itemset_length,rules,peak_heap_mb,baseline_heap_mb,retained_heap_mb,"
                    + "java_version,weka_version");
            writer.printf(Locale.US, "%s,%s,%d,%.6f,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%.1f,%.1f,%.1f,%s,%s%n", args[6], algorithm,
                    rows.size(), support, required, maxItems, data.numAttributes(), loadMs, totalMs, generationMs, totalMs - generationMs,
                    itemsets, maxLength, rules, peak / 1048576.0, baseline / 1048576.0, retained / 1048576.0, System.getProperty("java.version"),
                    weka.core.Version.VERSION);
        }
    }
}
