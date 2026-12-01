# Multiphase flow facility case study

## EXECUTIVE SUMMARY

This is a supplementary technical report for the Multiphase Flow Facility Case Study to facilitate the understanding of the process and the experiment and give support to get started with the benchmark dataset. The report starts with a brief overview of the facility, describing tests under different operating conditions and induced faults. Heterogeneous data was collected from various sources, including process data, high frequency ultrasonic data, high frequency pressure data, alarm, event and change data and videos. Each data acquisition system is described in detail. All tested scenarios are introduced; the operation sequences conducted to induce the faults manually and corresponding observations during the experiment are included. We continue with a summary of the dataset and it is stored for each of the tested scenarios. Some issues that may arise during data analysis and algorithm validation, and our recommendations of how to deal with them, are presented afterwards.

## OVERVIEW

### MULTIPHASE FLOW FACILITY

The benchmark case study is conducted on a multiphase flow facility in the Process System Engineering lab of Cranfield University. In this experiment, water and air are mixed to flow through the horizontal section and then separated. A number of different testing scenarios are implemented in order to generate data for both normal and faulty states. Figure 1 provides an overview of the configuration of pipelines and instrumentation of the test facility. The feed air and water flows are the inputs to the facility and their flow rates are controlled for implementing different operating conditions. Input flows are mixed in the mixing zone and directed through a horizontal pipeline to the 2” vertical riser, which has an S shape section connected midway along the riser. After reaching the top of the riser, the mixed flow is separated by two separators in sequence; the water flow returns to the storage tank and the air flow is exhausted to atmosphere after separation. The facility is instrumented with various pressure, flow rate, temperature and density sensors; all of the 17 process variables recorded in the tests are shown in Figure 1. The high frequency pressure sensors are distributed along the pipelines from the mixing zone to the riser top while the ultrasonic sensor is located at the riser top, as shown in Figure 1. Additionally, two transparent sections are installed on the riser bottom and top for observation of the flow regime. For more detailed information, such as additional tags and control loops, please refer to DeltaV Screenshots section in Appendix.

### MEASUREMENT SPECIFICATION

Sensors measuring different variables with different sampling rates have been installed on the test facility in order to obtain real-time data for both on-line monitoring and further off-line data analysis. Sensor readings are collected and stored along with their time stamps and alarm information during each experiment. Table 1 summarizes the data recorded in this case study.

Table 1: Data availability through the experiment

- Process variables: sampling rate 1 Hz; availability Continuous; platform DeltaV
- Alarm, event, change logs: sampling rate Event driven; availability Discrete event; platform DeltaV
- Doppler ultrasonic sensor: sampling rate 10 kHz; availability 60 s; platform LabView
- High frequency pressure sensors: sampling rate 5 kHz; availability 60 s; platform LabView
- Videos: sampling rate -; availability 30-60 s; platform Camera

## MEASUREMENT AVAILABILITY

In this section an overview of the data types available throughout the experiment, a summary of which can be found at Table 1, are given.

### PROCESS DATA

Process data was collected using DeltaV, which is a SCADA system provided by Emerson Process Management. It is responsible for the control of the process and provides a way toretrieve process data. DeltaV samples all of the connected sensors at 1 Hz. The selected process variables are listed in Table 2 with their corresponding tag and unit.

Table 2: Process Variables

- FT305/302: Input air flow rate (Sm3/h)
- FT305: Input air temperature (°C)
- PT312: Air delivery pressure (barg)
- FT102/104: Input water flow rate (kg/s)
- FT102: Input water temperature (°C)
- FT102: Input water density (kg/m3)
- PT417: Pressure in the mixing zone (barg)
- PT408: Pressure at the riser top (barg)
- PT403: Pressure in the top separator (barg)
- FT404: Top separator output air flow rate (m3/h)
- FT406: Top separator output water flow rate (kg/s)
- PT501: Pressure in the 3-phase separator (barg)
- PIC501: Air outlet valve 3-phase separator (%)
- LI502: Water-oil 3-level phase separator (%)
- LI503: Water coalescer level (%)
- LVC502-SR: Water coalescer outlet valve (%)
- LI101: Water tank level (m)
- FIC302/PID1/OUT.CV: Inlet air flow rate controller 1 valve opening (%)
- FIC302/PID1/SP.CV: Inlet air flow rate controller 1 set point (Sm3/h)
- FIC302/PID1/PV.CV: Inlet air flow rate controller 1 process value (Sm3/h)
- FIC301/PID1/OUT.CV: Inlet air flow rate controller 2 valve opening (%)
- FIC301/PID1/SP.CV: Inlet air flow rate controller 2 set point (Sm3/h)
- FIC301/PID1/PV.CV: Inlet air flow rate controller 2 process value (Sm3/h)
- FIC102/PID1/OUT.CV: Inlet water flow rate controller 1 valve opening (%)
- FIC102/PID1/SP.CV: Inlet water flow rate controller 1 set point (kg/s)
- FIC102/PID1/PV.CV: Inlet water flow rate controller 1 process value (kg/s)
- FIC101/PID1/OUT.CV: Inlet water flow rate controller 2 valve opening (%)
- FIC101/PID1/SP.CV: Inlet water flow rate controller 2 set point (kg/s)
- FIC101/PID1/PV.CV: Inlet water flow rate controller 2 process value (kg/s)

### ALARMS, EVENTS AND CHANGES

Alarms, events and changes were logged during the whole operation of the process. The alarm data consist of two types of alarms: critical value alarms monitor if sensor measurements exceed their critical values; module alarms indicate the health state of the sensors and their connectivity to the DeltaV system. The event data consist of logs of I/O related sensor failure events. Change data consist of a log of changes that the user made to the system or to the process, such as adjusting a valve position, acknowledging an alarm, changing the set point of a control valve and changing the critical value for a sensor. The data is stored in .csv format, the timestamp of the logs are in decreasing order. One log consists of the parameters described in Table 3.

Table 3: Alarm, Event, And Change Log Parameters

- Date/Time: Date and time in decreasing order (ms accuracy)
- Event Type: Alarm / Event / Change
- Category: Instrument / Process / User / Device
- Area: Test Section / Metering Section / Separation / Area A
- Node: Node name
- Module: Tag names
- Parameter: Parameter of event
- State: Active / Inactive / Acknowledged
- Level: Info / Warning / Critical
- Desc1: Extended tag
- Desc2: Additional description

In case of some sensor tags, only module alarms were enabled. The alarm interface for sensor tag FIC301 air flowrate controller is shown below on Figure 3 as an example. Although there is a list of possible alarms listed under the Alarms tab only the Module Alarm was enabled with a critical priority. We are currently investigating the case of Module Alarms to have a better understanding on which occasion they are getting triggered.

One may refer to the Alarm settings in DeltaV.xlsx in Technical Documents folder for furtherinformation about the alarm settings for the tags. As shown in Figure 4, the alarm limits are presented in meters for water and oil tank levels. For the alarm limits in percentage, their scales are provided for converting percentages into real values for the limits. Other information, such as the enabling status, is also included in the Remarks column.

## TESTED SCENARIOS

The experiment was conducted under 5 different scenarios. In addition to normal operating conditions, 4 different incipient or intermittent faults were tested. These faults were designed to simulate real process malfunctions, such as leakage, blockage or incorrect operation of the system. In the following section a detailed description is given for each tested scenario.

### NORMAL OPERATING CONDITIONS (0912 TEST9)

When developing algorithms and methods for process monitoring, a representative normal training dataset is essential for the success of the algorithms. In this benchmark case study normal data was collected with a continuous, stable flow regime. The corresponding air and water flow rate combinations are shown in Table 5. 13 normal datasets were recorded. The high frequency measurements were taken once the flow stabilized. Videos are recorded from the transparent section at the riser top.

### SLUGGING (0912 TEST10)

Slugging is an intermittent fault. The liquid builds up at the bottom of the riser blocking the gas flow. The pressure increases at the riser bottom till it is sufficient to push the air and water slug up to the riser top, at which point the water falls down and the cycle starts again. 7 slugging datasets were collected through the experiment, the set points of which are shown in Table 4. Videos are recorded from the transparent section at the riser top.

#### OPERATION SEQUENCE

The sheet named Operation Log 0912 in Operation log.xlsx records the operations (set point changes of input flow rates) during the flow condition test. As a demonstration of operation sequence during the flow condition test, input water (FT102/104) and air flow rates (FT305/302) after preliminary pre-processing are presented in Figure 5.

For each flow combination, data was recorded only after the flow regime stabilized; this was typically 5 - 7 minutes after adjusting the set point of input flow rates. The high frequency pressure and ultrasonic measurement were collected for 1 minute along while the flow regime video recorded at the riser top. Afterwards, the input flow rate was adjusted and the same procedure was repeated.

#### EXPECTED OUTCOME / OBSERVED OUTCOME

Table 5 presents the operating conditions (normal or slugging) determined by observing the flow regimes in pipelines under different combinations of input water and air flow rates. The operation log also specifies the operating conditions which were expected (presented in separate sheets) ahead of the experiment according to the flow regime map obtained in a similar experimental set up on the same rig.

Figure 6 shows time-series plots of selected data from different sources for the slugging case of 20 Sm^3 /h air, 0,1 kg/s water flow rate. The data is scaled to have values between zero and 1 to represent the data trends. The top three signals are process variables sampled at 1 Hz. The fourth signal shows the ultrasonic sensor sampled at 10 kHz, the fifth signal is a module alarm, which is triggered twice during the 60 second measurement period. The last signal shows a pressure signal sampled at 5 kHz.

### NORMAL OPERATING CONDITIONS (TEST11)

Since more healthy data under the same flow conditions are preferred as the training set for detecting the manually seeded faults (leakage, blockage and diverted flow), extra process measurement data under these two flow conditions specified by Table 6/8/10 without any fault are collected in a follow-up experiment. The operation log of this day can also be found in Operation log.xlsx. The alarm and event log was also collected for this period.

### AIR LEAKAGE (0911 TEST4/5/6)

The aim of this seeded fault scenario is to simulate a gradually developing air leakage in the input air pipeline. By opening valve V10 manually the air is partially leaked to the atmosphere. The valve was opened gradually simulating an incipient leakage with the valve positions being recorded along with the data. The set points of the air and water flow rates chosen for the air leakage tests are shown in Table 4 (“normal & faults”). Two tests were carried out, with high frequency measurements being taken once the flow had stabilized at its given set point for the selected valve position.

#### OPERATION SEQUENCE

Data was obtained for two healthy flow conditions for air leakage fault, as shown in Table 6. All tests were conducted after the flow condition stabilized.

For each test, valve V10 was opened gradually; the valve openings are shown in Table 7. Once the flow regime had stabilized after adjusting V10, high frequency pressure and ultrasonic sensor measurements were collected simultaneously for 1 min and if the phenomena were deemed interesting, videos of the flow regime at riser bottom and riser base were recorded.

All tests were stopped when a full air leakage was observed, i.e. there was no air in the riser. Higher input air flow rate in Test6 resulted in a larger final valve opening when the air was fully leaked.

#### OBSERVED OUTCOME

At the beginning of each test with a fixed air and water flow rate the valve was fully closed resulting in normal flow conditions. With the development of the air leakage, the flow regime in the riser shifts from normal to slugging. As the amount of input air is reduced an intermittent cyclic behaviour appears: first there is normal flow present, then the flow disappears, then water appears with big air bubbles, then the cycle starts again. This behaviour is very similar to severe slugging, although the reason behind it is not only due to the reduced air flow rate but also due to the pressure drop caused by the leakage. Once all of the input air leaked out, the pressure drops and only the water stays, leading to a continuous liquid only flow regime. Videos were recorded from the transparent section at the riser top to study this phenomenon.

### AIR BLOCKAGE (0907 TEST2/3)

The aim of this fault scenario is to simulate a gradually developing blockage in the input airline by manually closing valve V11. Initially for each set point with a fixed air and water flow rate the valve was fully open with normal flow conditions. The valve was then gradually closed. Similarly to the case of air leakage fault, the set points are shown in Table 8. The high frequency measurements were taken once the flow stabilized at its given set point for the selected valve position.

#### OPERATION SEQUENCE

The input airline blockage test was conducted under two healthy flow conditions, specified by Table 8. The same valve opening sequence of V11 for both conditions were used, from fully opening (90°) to 10°. Once the flow regime stabilized after adjusting V11, high frequency pressure and ultrasonic sensor measurements were acquired simultaneously for 1 min. There is no video record for this tested scenario. The sheet named Operation Log 0907 in Operation log.xlsx records the operations along with brief descriptions of observations.

#### OBSERVED OUTCOME

The flow regime for air blockage is different from the leakage case: as there is no pressure drop in the system the flow remains continuous, although mild slugging is observed.

### DIVERTED FLOW (0911 TEST7/8)

The aim of this fault scenario is to simulate a case of a mixed diverted flow. In real processes this fault could be caused by the incorrect operation of the system. The U39 bypass valve was gradually opened. The mixed flow is partially directed straight to the riser and partially directed into the horizontal pipeline before joining the riser. The set points are the same, as for the previous seeded faults, as shown in Table 4. The high frequency measurements were taken once the flow stabilized at a certain set point with a certain valve position.

#### OPERATION SEQUENCE

The valve opening and brief descriptions of observations can be found in “Operation Log 0911 ” in Operation log.xlsx. U39 was opened gradually while U38 remained unchanged. Once the flow regime stabilized after adjusting U39, high frequency pressure and ultrasonic sensor measurements were collected simultaneously for 1 min and if the phenomena were deemed interesting, videos of the flow regime at riser bottom and riser base were recorded.

#### OBSERVED OUTCOME

This seeded fault is different from the previous two faults, as there is no change in the flow regime in the riser and it is not observable at the riser top. However, at the riser bottom, at the transparent section the change is visible. With increasing the opening of U39 the air disappears from the transparent section showing that most of the air flow is directed straight to the riser. As the diverted flow fault is introduced between the beginning of the horizontal pipeline and the riser base, the high frequency pressure sensors are able to detect the change in the flow. Videos were recorded from the transparent section at the riser bottom.

## DATASETS

### DATA SUMMARY

Table 12: Data summary

- Air Blockage, Test2: process data yes; pressure yes; ultrasonic yes; alarms yes; videos N/A
- Air Blockage, Test3: process data yes; pressure yes; ultrasonic yes; alarms yes; videos N/A
- Air Leakage, Test4: process data yes; pressure yes; ultrasonic yes; alarms yes; videos no
- Air Leakage, Test5: process data yes; pressure yes; ultrasonic yes; alarms yes; videos yes
- Air Leakage, Test6: process data yes; pressure yes; ultrasonic yes; alarms yes; videos yes
- Diverted Flow, Test7: process data yes; pressure yes; ultrasonic yes; alarms yes; videos yes
- Diverted Flow, Test8: process data yes; pressure yes; ultrasonic yes; alarms yes; videos yes
- Flow conditions, Test9: process data yes; pressure yes; ultrasonic yes; alarms yes; videos yes
- Flow conditions, Test10: process data yes; pressure yes; ultrasonic yes; alarms yes; videos yes
- Flow conditions, Test11: process data yes; pressure no; ultrasonic no; alarms yes; videos no

## REMARKS FOR DATA ANALYSIS

### SWITCHING BETWEEN TWO INPUT VALVES

According to Fig 1, two parallel valves and corresponding control loops are applied to control the input water and air flow rates. For each individual time point, only one valve controls each input flow; switching between the two valves depends on the set point: VC 102 / 301 is used when the input water/air flow rates are relatively high; otherwise, VC 101 / 302 is used for smaller flow rates. The following switching rules apply for most tests. Moreover, the control valves for larger flow rates also have a larger variance of the controlled variables.

V_water = VC102 if SP_water ≥ 1 else VC101
V_air   = VC301 if SP_air > 150 else VC302

As shown in Figure 2 and Table 3, it is reasonable to combine the two FT readings as one input flow rate measurement for both water and air. One may observe that the reading of the FT on one control valve is not zero when the other valve is controlling the process. Therefore, a simple summation may not be the best way of combining the readings.

### DISTINGUISHING BETWEEN HEALTHY/SLUGGING CONDITIONS

It is necessary to highlight that, in the flow condition test, the expected and observed operating conditions are not always consistent with each other. The results in Table 4 are obtained by observing the flow regimes during testing, while the occurrence of slug should be determined by calculating superficial velocity of the fluid in the pipeline. Therefore, the flow conditions presented in Table 4 are only the suggestions of the authors and one is encouraged to conduct other clustering/classification methods on the data sets for better labelling of the flow combinations. 

### ALARMS AND EVENTS

Alarm, event and changed data is stored in .csv format with a decreasing timestamp. The data are stored for each experiment day in two files. The first file contains all the alarms, events and changes, whilst the second file contains only the alarms from the same day. The authors note that the alarm data may converted into binary vectors ahead of further processing.

### DATA SEGMENTATION

The data sets are collected according to different acquisition parameters. The process data is available continuously at a lower sampling rate (1 Hz) while high frequency pressure and ultrasonic measurements are collected in 60 - sec segments at much high sampling rates after each adjustment. Videos may or may not be taken simultaneously when the high frequency measurements are collected. The operation and alarm/event logs are event-triggered.

The authors recommend that the dispersed data sets should be segmented properly in order to allow them to be combined for analysis. For example, the 60-sec length segments of process data, which are synchronized with high frequency measurements, can be obtained by comparing their time stamps using operation logs. Other segment approaches can be considered as well.
