// What each scene means to me: shown when you hover it (`text`); a tap or click adds `more`, if there is one.
// Keys are the scene ids in main.js (SCENES[].id), plus the runner and the cart you ride in.
export const CAPTIONS = {
  desk: {
    title: 'The desk',
    text: "Where most days actually happen: code, papers, and a training curve I'm pretending not to watch. RL rewards patience more than typing speed.",
  },
  boulder: {
    title: 'Bouldering',
    text: 'Problem-solving with my hands instead of my head, and like research, staring at the wall only gets you so far.',
  },
  reading: {
    title: 'Reading by the pond',
    text: 'Asimov builds worlds out of rules; Christie hides the answer in plain sight. Both feel a little like math to me.',
  },
  runner: {
    title: 'A run in the woods',
    text: 'Runs are where tangled ideas untangle. The bug usually becomes obvious somewhere in the middle.',
  },
  press: {
    title: 'Stacking with 16 glimpses',
    text: "With only 16 noisy glimpses of the cubes, this policy stopped aiming: it slides red into green's side and lets contact do the alignment.",
    more: 'In 256 test episodes, 91% of presses succeeded against 67% of direct lifts, taking about the same time. ' +
      'Replayed from the simulator: a Franka Panda with Fin Ray fingers, policy N484, one pose per 50 ms control step.',
  },
  humanoid: {
    title: 'A humanoid that only sprints',
    text: 'A SAPG humanoid sprinting at 9 m/s. It never learned to walk, only to run, which says something about reward functions.',
    more: 'IsaacGym, trained with SAPG; both feet are off the ground 68% of the time, so it runs on a treadmill here. ' +
      'Its feet slip a little: that is in the simulation too.',
  },
  pour: {
    title: 'Pouring, glimpse by glimpse',
    text: 'Two arms pour 100 mL from a beaker into a test tube, seeing the vessels only through noisy glimpses.',
    more: 'When every glimpse costs, the policy buys just two: one under a second before the pour and one as the water starts to flow. ' +
      'Given 16 free it takes about 14, mostly during the pour. Both fill the tube from all 25 starts in about the same time.',
  },
  twoarm: {
    title: 'Tossing the stick',
    text: 'Two arms with dexterous hands turn a 20 cm stick into one target pose after another, tossing it from hand to hand.',
    more: 'Each target is matched to within 1.5 cm, and targets jump between the two sides, so the stick flies across 31 times ' +
      'in 29 s (50 targets). Nobody asked it to throw. The policy is PPO trained with RAgger, from our paper.',
  },
  piano: {
    title: 'At the piano',
    text: "When I'm not training policies, I'm at a piano. These keys replay my playing of \u201cOn My Way\u201d in a hotel lobby.",
    more: 'Transcribed from my phone video with a piano-transcription model (Kong et al. 2021), keeping the notes the recording ' +
      'preserves. Tap the speaker at the bottom right to hear it.',
  },
  teleop: {
    title: 'Teleoperation',
    text: 'Me in a Quest headset, collecting demonstrations. Each one is a few minutes of my life the robot gets to learn from.',
  },
  cart: {
    title: 'The ride',
    text: 'Grad school, roughly: long slow climbs, sudden drops. The physics is real (gravity, drag and friction, simulated every frame).',
  },
};
