// What each scene means to me: shown when you hover it (`text`); a tap or click adds `more`, if there is one.
// Keys are the scene ids in main.js (SCENES[].id), plus the runner and the cart you ride in.
export const CAPTIONS = {
  desk: {
    title: "My desk",
    text: "I pretend not to watch wandb obsessively. Most work done between 6pm and 6am.",
  },
  boulder: {
    title: "Bouldering/Climbing",
    text: "Another fun but infrequent hobby. I like to think of it as SAT-solving with hands and legs (with pull-up based scamming commonly practiced). I also like it for its intensity, especially when it is risky in the wild and everything else disappears except the climb at hand.",
  },
  reading: {
    title: "Book time",
    text: "My favorite pastime until soph year of high school. Intermittent now ~5-10/year.",
  },
  runner: {
    title: "Running",
    text: "I love running to clear my head. Especially to doo-pop and headbanger music.",
    more: "Just ran my first under-6-minute mile recently! Still training to run a half-marathon tho ugh.",
  },
  press: {
    title: "Interesting cube stacking policy",
    text: "No reward tuning. Just turned noise up. The policy slides red into green’s side and lets contact do the alignment.",
  },
  humanoid: {
    title: "Humanoid running",
    text: "Just for comic effect after seeing the hilarious humanoid 100m races.",
  },
  pour: {
    title: "Robust beaker-test-tube pouring",
    text: "This policy can pour just the same way we pour in a dark room! With very coarse position estimates, the policy learns to use the rims and contact to ensure nothing will spill before contact starts. No reward tuning etc.",
  },
  twoarm: {
    title: "RAgger, ICLR 2027",
    text: "We found an incredibly simple way to make PPO extremely good at many hard dexterous tasks (from DexPBT), one of which is the infamous two-arm reorientation problem. Enjoy the policy rollouts below trained with our method, RAgger. Paper will be up soon!",
    more: "The goal is to in-hand re-orient an object within a workspace repeatedly (up to 50 times per episode), often involving co-ordination between robots to get the object to near the target (targets can be close to either robot). RAgger is able to get to 44+ times, a first for on-policy RL!",
  },
  piano: {
    title: "My favorite hobby",
    text: "I’ve been playing for nearly 13 years now. I consider myself a play-by-ear + improvise person though I believe it was born mostly out of being impatient to play something nice without having to sight-read and practice.",
    more: "The audio is me improvising the chorus of “On My Way” at The Westin, Powai",
  },
  teleop: {
    title: "Collecting demonstrations in sim",
    text: "Pre-Claude era, we wrote a bunch of Unity apps to reconstruct and sync our simulation in VR, allowing us to collect lots and lots of demos. (huge time-sink tho lol)",
  },
  cart: {
    title: "The ride",
    text: "Grad school is one heck of a ride, innit. Also I (still) love building impractically large K’nex roller coasters.",
  },
};
