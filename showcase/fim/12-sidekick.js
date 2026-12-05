// The chosen sidekick: the LED matrix dither blob, without the drips, with the agent layer on top.
FIM.register(FIM.ditherKit({
  id: 'sidekick', label: 'Sidekick', matrix: true, pixel: 1.3, glow: 0.55, speed: 80,
  pal: FIM.paletteFor('orange'),
  plugin: (kit) => FIM.agentPlugin?.(kit) ?? null,
}));
