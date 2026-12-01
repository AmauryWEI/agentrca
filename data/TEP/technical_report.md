# Tennessee Eastman Process technical report

This document describes the Tennessee Eastman Process (TEP) dataset.
It contains process description, operating data, measurement definitions, manipulated-variable ranges, constraints, and disturbance definitions based on the original process-control benchmark paper by Downs and Vogel.
Section 6 records dataset conventions that are not defined by the original paper.

This is technical documentation, not a diagnostic procedure. It does not prescribe signal signatures, thresholds, feature extraction, or rules for selecting a diagnosis.

## 1. Process overview

The TEP is a simulated industrial chemical process that produces two liquid products, G and H, from four gaseous reactants, A, C, D, and E. Component B is inert and component F is an undesired byproduct. The process contains five major unit operations:

1. A reactor.
2. A product condenser.
3. A vapor-liquid separator.
4. A recycle compressor.
5. A product stripper.

The main reactions are:

```text
A(g) + C(g) + D(g) -> G(liq)   Product 1
A(g) + C(g) + E(g) -> H(liq)   Product 2
A(g) + E(g)        -> F(liq)   Byproduct
3D(g)              -> 2F(liq)  Byproduct
```

All four reactions are irreversible and exothermic. Their rates depend on temperature through an Arrhenius relationship and are approximately first order in reactant concentration. The reaction producing G has the higher activation energy and is therefore more temperature-sensitive.

### 1.1 Material path

- Streams 1, 2, and 3 supply A, D, and E, respectively.
- Stream 4 supplies a mixture of A and C. It also enters the stripper as stripping gas before joining the reactor feed through the stripper overhead.
- The combined feed enters the reactor as stream 6.
- The reactor contains a nonvolatile catalyst in its liquid phase and an internal cooling bundle that removes reaction heat.
- Reactor vapor leaves through stream 7 and passes through the product condenser.
- The condenser output enters the vapor-liquid separator.
- Noncondensed material is recycled through a centrifugal compressor in stream 8. A fraction leaves through the purge, stream 9, to limit the accumulation of inert B and byproduct F.
- Condensed material leaves the separator through stream 10 and enters the stripper.
- The stripper removes remaining reactants. Products G and H leave from the stripper base in stream 11.

The original process supports six operating modes with different G/H product ratios and production rates. Mode 1 is the base case: a 50/50 G/H mass ratio with nominal production rates of 7038 kg/h of G and 7038 kg/h of H.

## 2. Process model characteristics

The original simulator makes the following assumptions:

- Vapor components behave as ideal gases.
- Vapor-liquid equilibrium follows Raoult's law with Antoine vapor-pressure equations.
- Vessels are well mixed and have no distributed spatial parameters.
- The recycle compressor follows a centrifugal-compressor flow and pressure relationship and includes mechanical surge protection.
- Process measurements contain Gaussian noise with a standard deviation appropriate to each measurement type.
- Fast transmitter dynamics are not modeled.
- The model is intended for normal operation and process disturbances, not plant startup or shutdown.

The original paper defines the process model but does not prescribe one closed-loop control strategy. The simulator user supplies the control algorithms. Consequently, controller-dependent responses in a generated dataset depend on the controller used to produce that dataset, not only on the plant model described here.

## 3. Signal naming and units

The dataset contains 52 channels:

- 41 process measurements, corresponding to `XMEAS(1)` through `XMEAS(41)`.
- 11 manipulated-variable commands, corresponding to `XMV(1)` through `XMV(11)`.

The tables below map the paper's variable identifiers to the signal names used in the dataset.

Unit abbreviations:

- `kscmh`: thousand standard cubic metres per hour.
- `kg/h`: kilograms per hour.
- `m3/h`: cubic metres per hour.
- `kPa gauge`: kilopascals relative to atmospheric pressure.
- `degC`: degrees Celsius.
- `mol%`: mole percent.
- `%`: percent or a command on the normalized 0-100 XMV scale, as indicated by context.

### 3.1 Continuous process measurements

| Paper variable | Signal name | Description | Unit | Base-case value |
|---|---|---|---:|---:|
| XMEAS(1) | `AFeed` | A feed, stream 1 | kscmh | 0.25052 |
| XMEAS(2) | `DFeed` | D feed, stream 2 | kg/h | 3664.0 |
| XMEAS(3) | `EFeed` | E feed, stream 3 | kg/h | 4509.3 |
| XMEAS(4) | `AAndCFeed` | A and C feed, stream 4 | kscmh | 9.3477 |
| XMEAS(5) | `RecycleFlow` | Recycle flow, stream 8 | kscmh | 26.902 |
| XMEAS(6) | `ReactorFeedRate` | Reactor feed rate, stream 6 | kscmh | 42.339 |
| XMEAS(7) | `ReactorPressure` | Reactor pressure | kPa gauge | 2705.0 |
| XMEAS(8) | `ReactorLevel` | Reactor level | % | 75.000 |
| XMEAS(9) | `ReactorTemperature` | Reactor temperature | degC | 120.40 |
| XMEAS(10) | `PurgeRate` | Purge rate, stream 9 | kscmh | 0.33712 |
| XMEAS(11) | `ProductSeparatorTemperature` | Product separator temperature | degC | 80.109 |
| XMEAS(12) | `ProductSeparatorLevel` | Product separator level | % | 50.000 |
| XMEAS(13) | `ProductSeparatorPressure` | Product separator pressure | kPa gauge | 2633.7 |
| XMEAS(14) | `ProductSeparatorUnderflow` | Product separator underflow, stream 10 | m3/h | 25.160 |
| XMEAS(15) | `StripperLevel` | Stripper level | % | 50.000 |
| XMEAS(16) | `StripperPressure` | Stripper pressure | kPa gauge | 3102.2 |
| XMEAS(17) | `StripperUnderflow` | Stripper underflow, stream 11 | m3/h | 22.949 |
| XMEAS(18) | `StripperTemperature` | Stripper temperature | degC | 65.731 |
| XMEAS(19) | `StripperSteamFlow` | Stripper steam flow | kg/h | 230.31 |
| XMEAS(20) | `CompressorWork` | Compressor work | kW | 341.43 |
| XMEAS(21) | `ReactorCoolingWaterOutletTemperature` | Reactor cooling-water outlet temperature | degC | 94.599 |
| XMEAS(22) | `SeparatorCoolingWaterOutletTemperature` | Separator cooling-water outlet temperature | degC | 77.297 |

### 3.2 Sampled composition measurements

The analyzers do not behave like instantaneous continuous sensors in the original model. Reactor-feed and purge-gas analyzers take a sample every 0.1 h and have a 0.1 h dead time. The product analyzer takes a sample every 0.25 h and has a 0.25 h dead time. Between analyzer updates, a sampled value may remain unchanged.

| Paper variable | Signal name | Stream and component | Unit | Base-case value |
|---|---|---|---:|---:|
| XMEAS(23) | `ReactorFeedAComposition` | Reactor feed, stream 6, A | mol% | 32.188 |
| XMEAS(24) | `ReactorFeedBComposition` | Reactor feed, stream 6, B | mol% | 8.8933 |
| XMEAS(25) | `ReactorFeedCComposition` | Reactor feed, stream 6, C | mol% | 26.383 |
| XMEAS(26) | `ReactorFeedDComposition` | Reactor feed, stream 6, D | mol% | 6.8820 |
| XMEAS(27) | `ReactorFeedEComposition` | Reactor feed, stream 6, E | mol% | 18.776 |
| XMEAS(28) | `ReactorFeedFComposition` | Reactor feed, stream 6, F | mol% | 1.6567 |
| XMEAS(29) | `PurgeAComposition` | Purge gas, stream 9, A | mol% | 32.958 |
| XMEAS(30) | `PurgeBComposition` | Purge gas, stream 9, B | mol% | 13.823 |
| XMEAS(31) | `PurgeCComposition` | Purge gas, stream 9, C | mol% | 23.978 |
| XMEAS(32) | `PurgeDComposition` | Purge gas, stream 9, D | mol% | 1.2565 |
| XMEAS(33) | `PurgeEComposition` | Purge gas, stream 9, E | mol% | 18.579 |
| XMEAS(34) | `PurgeFComposition` | Purge gas, stream 9, F | mol% | 2.2633 |
| XMEAS(35) | `PurgeGComposition` | Purge gas, stream 9, G | mol% | 4.8436 |
| XMEAS(36) | `PurgeHComposition` | Purge gas, stream 9, H | mol% | 2.2986 |
| XMEAS(37) | `ProductDComposition` | Product, stream 11, D | mol% | 0.01787 |
| XMEAS(38) | `ProductEComposition` | Product, stream 11, E | mol% | 0.83570 |
| XMEAS(39) | `ProductFComposition` | Product, stream 11, F | mol% | 0.09858 |
| XMEAS(40) | `ProductGComposition` | Product, stream 11, G | mol% | 53.724 |
| XMEAS(41) | `ProductHComposition` | Product, stream 11, H | mol% | 43.828 |

### 3.3 Manipulated-variable commands

The `XMV` channels are normalized commands. Every XMV is represented on a 0-100 scale in the simulator, even when the corresponding physical variable is a flow. The simulator maps the normalized command to the physical low and high values shown below. Therefore, the unit of every XMV channel in the dataset is `%`; the engineering-unit range is contextual information rather than the unit of the stored value.

| Paper variable | Signal name | Physical meaning | Unit | Base command | Physical range |
|---|---|---|---:|---:|---|
| XMV(1) | `DFeedFlowSetpoint` | D feed flow command, stream 2 | % | 63.053 | 0-5811 kg/h |
| XMV(2) | `EFeedFlowSetpoint` | E feed flow command, stream 3 | % | 53.980 | 0-8354 kg/h |
| XMV(3) | `AFeedFlowSetpoint` | A feed flow command, stream 1 | % | 24.644 | 0-1.017 kscmh |
| XMV(4) | `AAndCFeedFlowSetpoint` | A and C feed flow command, stream 4 | % | 61.302 | 0-15.25 kscmh |
| XMV(5) | `CompressorRecycleValve` | Compressor recycle valve | % | 22.210 | 0-100% |
| XMV(6) | `PurgeValve` | Purge valve, stream 9 | % | 40.064 | 0-100% |
| XMV(7) | `ProductSeparatorPotLiquidFlowCommand` | Separator liquid-flow command, stream 10 | % | 38.100 | 0-65.71 m3/h |
| XMV(8) | `StripperLiquidProductFlowCommand` | Stripper product-flow command, stream 11 | % | 46.534 | 0-49.10 m3/h |
| XMV(9) | `StripperSteamValve` | Stripper steam valve | % | 47.446 | 0-100% |
| XMV(10) | `ReactorCoolingWaterFlowSetpoint` | Reactor cooling-water flow command | % | 41.106 | 0-227.1 m3/h |
| XMV(11) | `CondenserCoolingWaterFlowSetpoint` | Condenser cooling-water flow command | % | 18.114 | 0-272.6 m3/h |

The original simulator also defines `XMV(12)`, agitator speed, with a base command of 50 and a physical range of 150-250 rpm. The dataset does not include `XMV(12)`.

## 4. Operating objectives and constraints

The original benchmark describes the following plant-wide control objectives:

- Maintain process variables at their desired values.
- Keep operating conditions within equipment constraints.
- Minimize variability in product rate and product quality during disturbances.
- Minimize unnecessary movement of manipulated variables, especially feed valves that affect connected processes.
- Recover quickly and smoothly from disturbances, production-rate changes, and product-mix changes.

The principal published operating and shutdown constraints are:

| Process variable | Normal operating limits | Shutdown limits |
|---|---|---|
| Reactor pressure | No lower limit; maximum 2895 kPa | No lower limit; maximum 3000 kPa |
| Reactor level | 50-100%, corresponding to 11.8-21.3 m3 | 2.0-24.0 m3 |
| Reactor temperature | No lower limit; maximum 150 degC | No lower limit; maximum 175 degC |
| Product separator level | 30-100%, corresponding to 3.3-9.0 m3 | 1.0-12.0 m3 |
| Stripper base level | 30-100%, corresponding to 3.5-6.6 m3 | 1.0-8.0 m3 |

## 5. Disturbance catalog

The original simulator exposes 20 disturbance flags, `IDV(1)` through `IDV(20)`. A disturbance flag can be turned on or off independently. The paper defines the affected process variable and the form of each disturbance but does not provide a diagnostic signal signature.

| Dataset label | Paper variable | Disturbed quantity | Disturbance form |
|---|---|---|---|
| Fault 01 | IDV(1) | A/C feed ratio with B composition constant, stream 4 | Step |
| Fault 02 | IDV(2) | B composition with A/C ratio constant, stream 4 | Step |
| Fault 03 | IDV(3) | D feed temperature, stream 2 | Step |
| Fault 04 | IDV(4) | Reactor cooling-water inlet temperature | Step |
| Fault 05 | IDV(5) | Condenser cooling-water inlet temperature | Step |
| Fault 06 | IDV(6) | A feed loss, stream 1 | Step |
| Fault 07 | IDV(7) | C header pressure loss or reduced availability, stream 4 | Step |
| Fault 08 | IDV(8) | A, B, and C feed composition, stream 4 | Random variation |
| Fault 09 | IDV(9) | D feed temperature, stream 2 | Random variation |
| Fault 10 | IDV(10) | C feed temperature, stream 4 | Random variation |
| Fault 11 | IDV(11) | Reactor cooling-water inlet temperature | Random variation |
| Fault 12 | IDV(12) | Condenser cooling-water inlet temperature | Random variation |
| Fault 13 | IDV(13) | Reaction kinetics | Slow drift |
| Fault 14 | IDV(14) | Reactor cooling-water valve | Sticking |
| Fault 15 | IDV(15) | Condenser cooling-water valve | Sticking |
| Fault 16 | IDV(16) | Unspecified | Unknown |
| Fault 17 | IDV(17) | Unspecified | Unknown |
| Fault 18 | IDV(18) | Unspecified | Unknown |
| Fault 19 | IDV(19) | Unspecified | Unknown |
| Fault 20 | IDV(20) | Unspecified | Unknown |

The original paper recommends applying disturbances 14-20 together with another listed disturbance or a setpoint change and allowing 24-48 simulated hours for their full effect. A later dataset generator may use a different experimental protocol; that protocol is not specified in the original paper.

## 6. Dataset conventions

The following conventions describe the dataset rather than the original 1993 simulator specification:

- Each observation contains the 52 channels listed in Section 3: `XMEAS(1-41)` followed by `XMV(1-11)`.
- Samples are spaced 180 seconds, or 3 minutes, apart.
- An observation window contains 20 consecutive samples per signal, ordered from earliest to latest.
- Twenty points on a 3-minute sampling grid have 57 minutes between the first and last timestamps and represent 20 consecutive 3-minute sample intervals, nominally one hour of process operation.
- `XMV(12)`, agitator speed, is not included.
- The candidate states are `Normal` and Faults 01, 02, 04, 05, 06, 07, 08, 10, 11, 12, 13, and 14. Faults 03, 09, and 15 and the unspecified Faults 16-20 are not included.

## 7. Interpretation boundary

This report provides the plant structure, variable semantics, units, operating context, and disturbance definitions needed to interpret an observation window. It intentionally does not provide:

- Empirical signal rankings for individual faults.
- Expected high, low, noisy, or correlated patterns for a diagnosis.
- Baseline statistics, thresholds, residuals, or learned representations.
- A step-by-step diagnostic workflow.

Any diagnosis made from this report and an observation window must therefore be inferred directly from the documented process and the supplied observations.

## References

1. J. J. Downs and E. F. Vogel, "A plant-wide industrial process control problem," *Computers & Chemical Engineering*, 17(3), 245-255, 1993. DOI: 10.1016/0098-1354(93)80018-I.
