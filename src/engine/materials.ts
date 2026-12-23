import * as THREE from 'three';
import type { ArmorMaterialKey } from '../types';

export interface ArmorMaterialPreset {
  key: ArmorMaterialKey;
  label: string;
  caption: string;
  swatch: string;
  outer: THREE.MeshStandardMaterialParameters;
  liner: THREE.MeshStandardMaterialParameters;
}

export const ARMOR_MATERIALS: Record<ArmorMaterialKey, ArmorMaterialPreset> = {
  bronze: {
    key: 'bronze',
    label: '古铜',
    caption: '暖金 · 锻打',
    swatch: '#a77d51',
    outer: { color: 0x9d7b54, metalness: 0.8, roughness: 0.42, envMapIntensity: 0.78 },
    liner: { color: 0x2d231a, metalness: 0.25, roughness: 0.78, envMapIntensity: 0.45 },
  },
  steel: {
    key: 'steel',
    label: '素钢',
    caption: '冷银 · 抛光',
    swatch: '#9aa6ad',
    outer: { color: 0x8e999f, metalness: 0.84, roughness: 0.4, envMapIntensity: 0.7 },
    liner: { color: 0x2c3236, metalness: 0.3, roughness: 0.72, envMapIntensity: 0.45 },
  },
  obsidian: {
    key: 'obsidian',
    label: '玄铁',
    caption: '墨色 · 哑光',
    swatch: '#3c444d',
    outer: { color: 0x46505b, metalness: 0.82, roughness: 0.4, envMapIntensity: 0.86 },
    liner: { color: 0x171a1e, metalness: 0.25, roughness: 0.8, envMapIntensity: 0.4 },
  },
};

export const ARMOR_MATERIAL_ORDER: ArmorMaterialKey[] = ['bronze', 'steel', 'obsidian'];

export function createArmorMaterials(key: ArmorMaterialKey): [THREE.MeshStandardMaterial, THREE.MeshStandardMaterial] {
  const preset = ARMOR_MATERIALS[key];
  const outer = new THREE.MeshStandardMaterial({
    ...preset.outer,
    roughness: preset.outer.roughness,
    metalness: preset.outer.metalness,
  });
  outer.name = `Armor_${key}_outer`;
  const liner = new THREE.MeshStandardMaterial({
    ...preset.liner,
    roughness: preset.liner.roughness,
    metalness: preset.liner.metalness,
  });
  liner.name = `Armor_${key}_liner`;
  return [outer, liner];
}

export interface ClaySet {
  body: THREE.MeshStandardMaterial;
  dark: THREE.MeshStandardMaterial;
  bone: THREE.MeshStandardMaterial;
}

export function createClayMaterials(): ClaySet {
  return {
    body: new THREE.MeshStandardMaterial({
      color: 0x898680,
      roughness: 0.78,
      metalness: 0.02,
      envMapIntensity: 0.65,
    }),
    dark: new THREE.MeshStandardMaterial({
      color: 0x2d2f31,
      roughness: 0.48,
      metalness: 0.04,
      envMapIntensity: 0.65,
    }),
    bone: new THREE.MeshStandardMaterial({
      color: 0x999286,
      roughness: 0.64,
      metalness: 0.02,
      envMapIntensity: 0.65,
    }),
  };
}
