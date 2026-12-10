//! Topological 128-sample WebAudio processing graph (`ATP-7B-6`).

use std::collections::VecDeque;

use qualia_audio::spatial::SpatialListener;

use crate::nodes::AudioNodeKind;
use crate::{MAX_GRAPH_NODES, RENDER_QUANTUM_FRAMES, WebAudioError};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AudioNodeId(pub usize);

#[derive(Clone, Debug)]
struct GraphNodeEntry {
    kind: AudioNodeKind,
    inputs: Vec<AudioNodeId>,
    outputs: Vec<AudioNodeId>,
}

/// Directed acyclic WebAudio processing graph operating in 128-sample quanta.
#[derive(Clone, Debug)]
pub struct AudioGraph {
    nodes: Vec<GraphNodeEntry>,
    destination_id: AudioNodeId,
    pub listener: SpatialListener,
}

impl Default for AudioGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioGraph {
    pub fn new() -> Self {
        let dest = GraphNodeEntry {
            kind: AudioNodeKind::Destination,
            inputs: Vec::new(),
            outputs: Vec::new(),
        };
        Self {
            nodes: vec![dest],
            destination_id: AudioNodeId(0),
            listener: SpatialListener::default(),
        }
    }

    pub fn destination(&self) -> AudioNodeId {
        self.destination_id
    }

    pub fn add_node(&mut self, kind: AudioNodeKind) -> Result<AudioNodeId, WebAudioError> {
        if self.nodes.len() >= MAX_GRAPH_NODES {
            return Err(WebAudioError::TooManyNodes);
        }
        let id = AudioNodeId(self.nodes.len());
        self.nodes.push(GraphNodeEntry {
            kind,
            inputs: Vec::new(),
            outputs: Vec::new(),
        });
        Ok(id)
    }

    pub fn node(&self, id: AudioNodeId) -> Result<&AudioNodeKind, WebAudioError> {
        self.nodes
            .get(id.0)
            .map(|n| &n.kind)
            .ok_or(WebAudioError::UnknownNode(id))
    }

    pub fn node_mut(&mut self, id: AudioNodeId) -> Result<&mut AudioNodeKind, WebAudioError> {
        self.nodes
            .get_mut(id.0)
            .map(|n| &mut n.kind)
            .ok_or(WebAudioError::UnknownNode(id))
    }

    pub fn connect(&mut self, src: AudioNodeId, dst: AudioNodeId) -> Result<(), WebAudioError> {
        if src.0 >= self.nodes.len() {
            return Err(WebAudioError::UnknownNode(src));
        }
        if dst.0 >= self.nodes.len() {
            return Err(WebAudioError::UnknownNode(dst));
        }
        if !self.nodes[src.0].outputs.contains(&dst) {
            self.nodes[src.0].outputs.push(dst);
        }
        if !self.nodes[dst.0].inputs.contains(&src) {
            self.nodes[dst.0].inputs.push(src);
        }
        // Fail closed on cycles
        let _order = self.topo_order()?;
        Ok(())
    }

    fn topo_order(&self) -> Result<Vec<AudioNodeId>, WebAudioError> {
        let n = self.nodes.len();
        let mut indegree = vec![0usize; n];
        for (i, entry) in self.nodes.iter().enumerate() {
            indegree[i] = entry.inputs.len();
        }
        let mut q = VecDeque::new();
        for (i, &deg) in indegree.iter().enumerate() {
            if deg == 0 {
                q.push_back(AudioNodeId(i));
            }
        }
        let mut order = Vec::with_capacity(n);
        while let Some(u) = q.pop_front() {
            order.push(u);
            for &v in &self.nodes[u.0].outputs {
                indegree[v.0] -= 1;
                if indegree[v.0] == 0 {
                    q.push_back(v);
                }
            }
        }
        if order.len() != n {
            return Err(WebAudioError::CycleDetected);
        }
        Ok(order)
    }

    /// Renders one 128-sample quantum across the graph and returns destination channels.
    pub fn render_quantum(
        &mut self,
        start_time_s: f64,
        sample_rate: f32,
        destination_channels: usize,
    ) -> Result<Vec<Vec<f32>>, WebAudioError> {
        let order = self.topo_order()?;
        let n = self.nodes.len();
        let mut node_outputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n];
        let listener = self.listener;

        for id in order {
            let input_ids = self.nodes[id.0].inputs.clone();
            let mut mixed_in = sum_inputs(&input_ids, &node_outputs);

            let out = match &mut self.nodes[id.0].kind {
                AudioNodeKind::Destination => {
                    normalize_channels(&mut mixed_in, destination_channels);
                    mixed_in
                }
                AudioNodeKind::Oscillator(osc) => {
                    let mut mono = [0.0f32; RENDER_QUANTUM_FRAMES];
                    osc.process_quantum(start_time_s, sample_rate, &mut mono);
                    vec![mono.to_vec()]
                }
                AudioNodeKind::BufferSource(src) => {
                    let mut out_ch = Vec::new();
                    src.process_quantum(start_time_s, sample_rate, &mut out_ch);
                    out_ch
                }
                AudioNodeKind::Gain(gain) => {
                    gain.process_quantum(start_time_s, sample_rate, &mut mixed_in);
                    mixed_in
                }
                AudioNodeKind::BiquadFilter(flt) => {
                    flt.process_quantum(start_time_s, sample_rate, &mut mixed_in);
                    mixed_in
                }
                AudioNodeKind::Delay(delay) => {
                    delay.process_quantum(start_time_s, sample_rate, &mut mixed_in);
                    mixed_in
                }
                AudioNodeKind::DynamicsCompressor(comp) => {
                    comp.process_quantum(start_time_s, sample_rate, &mut mixed_in);
                    mixed_in
                }
                AudioNodeKind::ChannelSplitter(sp) => {
                    normalize_channels(&mut mixed_in, sp.outputs.max(1));
                    mixed_in
                }
                AudioNodeKind::ChannelMerger(mg) => {
                    let mut merged = Vec::with_capacity(mg.inputs.max(1));
                    for inp in &input_ids {
                        if let Some(ch0) = node_outputs[inp.0].first() {
                            merged.push(ch0.clone());
                        }
                    }
                    normalize_channels(&mut merged, mg.inputs.max(1));
                    merged
                }
                AudioNodeKind::Analyser(an) => {
                    if let Some(ch0) = mixed_in.first() {
                        an.push_mono(ch0);
                    }
                    mixed_in
                }
                AudioNodeKind::Panner(panner) => {
                    let mut stereo = Vec::new();
                    panner.process_quantum(&listener, sample_rate, &mixed_in, &mut stereo)?;
                    stereo
                }
            };
            node_outputs[id.0] = out;
        }

        Ok(std::mem::take(&mut node_outputs[self.destination_id.0]))
    }
}

fn sum_inputs(input_ids: &[AudioNodeId], node_outputs: &[Vec<Vec<f32>>]) -> Vec<Vec<f32>> {
    if input_ids.is_empty() {
        return vec![vec![0.0; RENDER_QUANTUM_FRAMES]];
    }
    let max_ch = input_ids
        .iter()
        .map(|id| node_outputs[id.0].len())
        .max()
        .unwrap_or(1)
        .max(1);
    let mut acc = vec![vec![0.0f32; RENDER_QUANTUM_FRAMES]; max_ch];
    for id in input_ids {
        let src = &node_outputs[id.0];
        if src.is_empty() {
            continue;
        }
        if src.len() == 1 && max_ch >= 2 {
            // W3C mono-to-stereo/multichannel upmix
            for ch in acc.iter_mut() {
                for (d, &s) in ch.iter_mut().zip(src[0].iter()) {
                    *d += s;
                }
            }
        } else {
            for (c, s_ch) in src.iter().enumerate() {
                for (d, &s) in acc[c].iter_mut().zip(s_ch.iter()) {
                    *d += s;
                }
            }
        }
    }
    acc
}

fn normalize_channels(channels: &mut Vec<Vec<f32>>, target: usize) {
    if target == 0 {
        return;
    }
    if channels.len() == 1 && target == 2 {
        let ch0 = channels[0].clone();
        channels.push(ch0);
        return;
    }
    if channels.len() == 2 && target == 1 {
        let mut mono = vec![0.0f32; RENDER_QUANTUM_FRAMES];
        for i in 0..RENDER_QUANTUM_FRAMES {
            mono[i] = 0.5 * (channels[0][i] + channels[1][i]);
        }
        channels.clear();
        channels.push(mono);
        return;
    }
    channels.resize_with(target, || vec![0.0; RENDER_QUANTUM_FRAMES]);
    for ch in channels.iter_mut() {
        ch.resize(RENDER_QUANTUM_FRAMES, 0.0);
    }
}
