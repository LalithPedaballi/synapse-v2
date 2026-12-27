import { AdditiveBlending, ShaderMaterial } from 'three'

const depthFade = `float depthFade(float depth) { return exp(-max(depth - 6., 0.) * .0063); }`
const activity = `
float gate(float layer) {
  if (stage < -1.5) return 1.;
  return 1. - smoothstep(.05, 1.15, layer - stage);
}
float front(float layer) { return exp(-pow((layer - sweep) * .66, 2.)) * live; }
`
const uniforms = () => ({
  time: { value: 0 }, finish: { value: 0 }, exposure: { value: 1 }, sweep: { value: -3 }, live: { value: 0 }, stage: { value: -2 },
  energyByLayer: { value: new Float32Array(32) }, componentFocus: { value: -1 }, attentionDim: { value: 0 }, selected: { value: -99 }, head: { value: -99 }, pointScale: { value: 1 }, transition: { value: 1 }, speed: { value: 1 },
})
const look = { transparent: true, blending: AdditiveBlending, depthWrite: false, toneMapped: false }

export function neuronMaterial() {
  return new ShaderMaterial({
    ...look, uniforms: uniforms(),
    vertexShader: `
      attribute vec3 tint;
      attribute vec3 meta;
      attribute float activation, previous, componentCode;
      uniform float time, pointScale, sweep, live, selected, head, transition, stage, componentFocus, finish, exposure;
      varying vec3 hue;
      varying float power;
      ${depthFade}
      ${activity}
      void main() {
        vec4 view = modelViewMatrix * vec4(position, 1.);
        float value = mix(previous, activation, smoothstep(0., 1., transition));
        float magnitude = abs(value);
        float pulse = front(meta.x);
        float pick = 1. - step(.1, abs(selected - meta.x));
        float structure = .61 + .39 * meta.y;
        float structureDrift = .966 + .034 * sin(time * .53 + position.y * .8 + position.z * 1.7);
        float region = componentFocus < 0. ? 1. : .22 + .78 * (1. - step(.1, abs(componentCode-componentFocus)));
        float inspected = pick * (1. - step(.1, abs(head - meta.z)));
        float activityWeight = gate(meta.x) * mix(.72, .21, finish);
        float signal = (magnitude * activityWeight * (.40 + pulse*.55) + pulse*.44 + inspected*.48) * region;
        vec3 signedTint = value < 0. ? tint * vec3(1.06,.89,1.26) : tint * vec3(.96,1.19,1.35);
        hue = mix(tint, signedTint, magnitude * activityWeight);
        hue = mix(hue, vec3(.61,.86,1.), min(.77, signal*.65));
        float outputRegion = 1. - step(.1, abs(componentCode - 11.));
        hue = mix(hue, vec3(1.,.66,.27), outputRegion * pulse * .73);
        hue = mix(hue, vec3(.36,.93,.66), outputRegion * finish * .82);
        power = (.75 * exposure * structure * structureDrift + signal + .17 * pick + outputRegion*(finish*.24+pulse*.30))
          * depthFade(-view.z);
        gl_PointSize = clamp(pointScale * (166. + 87. * meta.y + 44. * signal) / max(4., -view.z), 2.1, 22.);
        gl_Position = projectionMatrix * view;
      }`,
    fragmentShader: `
      varying vec3 hue;
      varying float power;
      void main() {
        vec2 uv = gl_PointCoord * 2. - 1.;
        float r = length(uv);
        float halo = exp(-r * r * 7.2) * (1. - smoothstep(.54,1.,r));
        float core = exp(-r * r * 15.);
        gl_FragColor = vec4(mix(hue, vec3(.83,.93,1.), core*.46), min(.96, (core*.95+halo*.16)*power));
        #include <colorspace_fragment>
      }`,
  })
}
export function connectionMaterial() {
  return new ShaderMaterial({
    ...look, uniforms: uniforms(),
    vertexShader: `
      attribute vec3 tint;
      attribute vec4 meta;
      uniform float sweep, live, stage, attentionDim;
      uniform float energyByLayer[32];
      varying vec3 hue;
      varying vec4 info;
      ${depthFade}
      ${activity}
      void main() {
        vec4 view = modelViewMatrix * vec4(position, 1.);
        float weight=energyByLayer[int(clamp(meta.x + 1.,0.,31.))];
        hue=mix(tint,vec3(.20,.67,1.),weight*.24);
        info=vec4(meta.y * (1.-attentionDim*.45) * depthFade(-view.z),meta.z,meta.w,(front(meta.x)+weight*.15*live)*gate(meta.x));
        gl_Position=projectionMatrix*view;
      }`,
    fragmentShader: `
      uniform float time, speed;
      varying vec3 hue;
      varying vec4 info;
      void main() {
        float pulse=pow(max(0.,cos((info.y - time*speed*.82 + info.z)*6.283)),12.);
        float taper=.48+.52*sin(info.y*3.14159);
        gl_FragColor=vec4(hue, info.x*taper*(.14 + info.w*(.24 + pulse*.42)));
        #include <colorspace_fragment>
      }`,
  })
}
export function signalMaterial() {
  return new ShaderMaterial({
    ...look, uniforms: uniforms(),
    vertexShader: `
      attribute vec3 destination,bend,tint;
      attribute vec2 meta;
      uniform float time,sweep,live,stage,pointScale,speed;
      varying vec3 hue;
      varying float intensity;
      varying vec2 direction;
      ${depthFade}
      ${activity}
      void main() {
        float t=fract(time*speed*(.5+meta.y*.38)+meta.y);
        vec3 pos=mix(mix(position,bend,t),mix(bend,destination,t),t);
        vec4 view=modelViewMatrix*vec4(pos,1.);
        gl_Position=projectionMatrix*view;
        vec4 next=projectionMatrix*modelViewMatrix*vec4(mix(bend-position,destination-bend,t)+pos,1.);
        direction=normalize(next.xy/next.w-gl_Position.xy/gl_Position.w+vec2(.000001));
        intensity=front(meta.x)*gate(meta.x)*sin(t*3.14159)*depthFade(-view.z);
        gl_PointSize=clamp(pointScale*490./max(4.,-view.z),2.,23.);
        hue=tint;
      }`,
    fragmentShader: `
      varying vec3 hue;
      varying float intensity;
      varying vec2 direction;
      void main() {
        vec2 q=(gl_PointCoord-.5)*vec2(2.,-2.);
        float along=dot(q,direction);
        float away=abs(dot(q,vec2(-direction.y,direction.x)));
        float head=exp(-dot(q-direction*.24,q-direction*.24)*23.);
        float trail=exp(-away*away*47.) * smoothstep(-.99,-.10,along) * (1.-smoothstep(.08,.45,along));
        gl_FragColor=vec4(mix(hue,vec3(.82,.95,1.),head*.63),intensity*(head*.93+trail*.6));
        #include <colorspace_fragment>
      }`,
  })
}
