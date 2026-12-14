# Antti’s Brain IV · The listening loop

[Download the offline lab](https://raw.githubusercontent.com/anttiluode/AnttisBrainIV/main/index.html) and open it in your browser. Use Save As if your browser shows the HTML source. The [earlier hosted loop](https://anttiluode.github.io/AnttisBrain3/iv/) contains only the wave experiment.

## Transformer experiment

Click **Transformer** in the standalone page. Inspect saved scores from a frozen SmolLM2-135M across two word orders and seven readouts. Plain linear decoding did best on the reworded task. The model's own two-token answer remained at chance. [Results, controls and reproduction instructions](TRANSFORMER.md) · [Raw summary](report.txt).

## Listening loop

Run `node test.cjs` beside it to reproduce [the checks](results.txt). The test extracts the simulation directly from the page.

![A pulse travels around three rotation gates](preview.jpg)

## Try the ambiguous pair

Pick **Six events** and **Blind**. The ordinary probe cannot distinguish AAABBB from AABABB. Click **+ 90° turn** without changing the history. Check the decoded answer with Reveal. In **Two events**, the ordinary wave already separates AB and BA. Drag the slider or cut a gate and repeat.

The page keeps the chosen word for display and reveal. The numerical decoder receives only the port vector and two candidate templates computed in a canonical frame. The cut setting explicitly disables the UI verdict. The independent test measures the cut response without this UI rule.

## Exact snapshot result

Use the 24 proper signed permutation matrices in three dimensions. A and B are positive quarter-turns around X and Y. Draw P and Q independently and uniformly from this group. Initialize three gates

    U = P        V = Q P⁻¹        W = Q⁻¹

For every event R, broadcast R and update each gate locally

    U ← R U      V ← R V R⁻¹      W ← R W R⁻¹

No write step needs to know the earlier event. The loop product H = W V U starts at identity and becomes R H. After AB it equals BA in matrix notation, with the rightmost matrix acting first.

For each fixed history the initial 576 triples map bijectively to the 576 triples with that product. Each update is invertible. Any two final gates determine the third given the product, so every pair occurs exactly once for each history. Even an optimal classifier has only 50% accuracy on balanced AB and BA given those snapshots. This proof refers to the gates alone. The random frames must be fresh and hidden. Knowing the initial U gives H = U_final U_initial⁻¹. Observing the public writes also defeats privacy.

This is engineered group secret sharing with a wave readout. A fading covariance alone can reveal recency locally, so the exact test uses masked rotations instead. There is no learned writer, autonomous plasticity or demonstrated biological mechanism. No arithmetic tensor theorem is required. Directly multiplying three matrices is cheaper.

## Why the echoes coincide

A 96-site periodic spring chain carries three real components. Edge j has potential ½‖x[j+1] − G[j]x[j]‖². The reverse force uses the transpose. Gates occupy edges 16, 48, 80. Other edges use identity. The step uses 0.998 velocity retention and squared time step 0.64. The pulse is an even Gaussian truncated at ten sites on each side of the port, initially at rest. The optional fourth rotation A occupies edge 84, outside the launch support. Writing and probing are separate.

Changing local coordinate frames can move every rotation into a single seam while keeping the port and initial pulse fixed. Paths returning after opposite winding numbers contribute equal scalar coefficients by reflection. Each pair acts through Hᵏ + H⁻ᵏ, so H and its inverse agree at the port for **every** tick. Waiting longer at that port cannot resolve this pair. AAABBB and AABABB have distinct inverse products. The extra analyzer changes the loop to AH. In general AH⁻¹ differs from (AH)⁻¹.

With a fixed launch along (1,2,3)/√14, average the three signed components over ticks 114 through 126. The ordinary returns split the 24 rotations into 17 classes. Concatenating the ordinary and modified vectors separates all 24 in enumeration. Minimum Euclidean separation is about 0.2206. This is finite-state identification. Among 924 words with six A and six B events only 12 products occur and the ordinary probe resolves eight classes. No readout of the product can reconstruct those full histories.

## Checks and boundaries

* The interactive two-template decoder is checked on both pairs under both probes for all 576 initializations. The six-event ordinary result is always ambiguous.
* A separate X launch with a simple signed Z rule reads AB and BA in 1,152/1,152 cases. Replacing B with the inverse of A or cutting any one gate yields 576/1,152 with ties assigned to BA. Taking the port magnitude loses the difference to floating-point precision over the first 200 ticks.
* Adding independent Gaussian noise to each signed Z sample at standard deviations 0.1, 0.5 and 1 in launch units gives 1,152, 1,098 and 916 correct respectively in one seeded simulation. These are repeated noisy observations of two clean signals. The 576 frames are gauge copies, not 576 independent tasks.
* A one-bit XOR sharing scheme could meet the two-label secrecy target. The richer question is which rotations remain observable under different probes. Sensor drift, imperfect springs and noise on the writes remain untested.
