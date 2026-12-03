import { Accordion } from "../components/Accordion";
import { PageHeader, formatNumber } from "../components/ui";
import { ThemeToggle } from "../components/ThemeToggle";
import history from "../data/experiments.json";
import learning from "../data/learning-history.json";

export function Help({ theme, onToggleTheme }) {
  const champion = history.experiments.find((entry) => entry.code === history.champion);
  const finalMap = history.benchmarks.native.val_id[champion.code].metrics.map50_95;
  const lastEpoch = learning.runs.find((entry) => entry.code === champion.code).rows.at(-1);
  const scientific = [
    ["Pourquoi deux pays au départ ?", "India et Japan définissent les sources ID initiales. Leurs partitions historiques de validation et de test restent inchangées pour comparer les modèles sur les mêmes données."],
    ["Pourquoi deux évaluateurs ?", "Ultralytics fournit les métriques natives du détecteur ; COCOeval apporte une évaluation selon un protocole COCO explicite. Leurs paramètres et agrégations diffèrent : les résultats restent séparés. Le F1 natif moyenné par classe est distinct du F1 COCOeval à seuil fixe."],
    ["Pourquoi les performances OOD sont-elles faibles ?", "Les différences d’échelle, de revêtement, de prise de vue et d’annotations peuvent contribuer au changement de domaine, sans cause unique démontrée. Norway DEV est un domaine externe de développement ; Czech OOD est un domaine hors distribution déjà consulté, utilisé comme diagnostic post hoc. La robustesse OOD générale n’est pas validée."],
    ["Pourquoi B5_DG a-t-il été sélectionné ?", `B5_DG est le champion annoncé, sélectionné sur Val ID avec COCOeval dans le protocole final standard_640, sans sélection sur Czech. Son benchmark final Ultralytics Val ID atteint ${formatNumber(finalMap * 100, 3)} % de mAP50–95 ; les ${formatNumber(lastEpoch["metrics/mAP50-95(B)"] * 100, 3)} % de l’époque ${lastEpoch.epoch} appartiennent à l’historique d’entraînement. B5_DG ajoute RandomGamma à B5_Control ; une seule expérience par configuration ne démontre pas de significativité statistique.`],
    ["Les prédictions constituent-elles un diagnostic ?", "Non. RoadGuard-OOD est un prototype universitaire d’aide à l’inspection : ses prédictions ne constituent pas un diagnostic de sécurité routière. Une absence de détection ne garantit pas l’absence de dégradation ; l’interprétation humaine reste nécessaire."],
    ["Pourquoi YOLO11n puis YOLO11s ?", "B0 à B3 utilisent YOLO11n ; B4, B5_Control et B5_DG utilisent YOLO11s. B4 étudie l’augmentation de capacité sur India/Japan. Cette capacité supplémentaire augmente aussi le coût de calcul et ne garantit pas un gain de généralisation OOD."],
    ["Pourquoi sept modèles ?", `Les ${history.experiments.length} modèles étudient une progression expérimentale : B0, référence ; B1, photométrie ; B2, volume ID ; B3, ajout de China MotorBike ; B4, capacité YOLO11s ; B5_Control, configuration India/Japan/USA ; B5_DG, ajout de RandomGamma. Chaque modèle dispose de 50 époques archivées ; cette progression n’isole pas tous les facteurs.`],
    ["Pourquoi utiliser l’USA et non un entraînement avec les quatre pays ?", "B3 explore India/Japan/China MotorBike après exclusion des images contenant Repair ; B5_Control et B5_DG explorent India/Japan/USA. Aucun entraînement cumulatif avec ces quatre pays n’a été réalisé. Ces configurations, dont les architectures et initialisations diffèrent, ne prouvent ni la supériorité de l’USA sur China ni une composition géographique optimale."],
    ["Quelle est la différence entre ID et OOD ?", "ID désigne les distributions de référence, ici les partitions communes India/Japan de validation et de test. OOD désigne un changement de distribution, notamment géographique pour Czech. Les sources d’entraînement varient selon les modèles ; Norway DEV reste un domaine externe de développement distinct du test ID et du diagnostic Czech."],
    ["Que signifie mAP50–95 ?", "La mAP50–95 moyenne les AP des classes pour des seuils IoU de 0,50 à 0,95, par pas de 0,05. Elle évalue la détection et la précision de localisation selon le protocole de l’évaluateur ; ce n’est pas un pourcentage d’images entièrement correctes."],
    ["Quelle est la différence entre précision, rappel et F1-score ?", "La précision mesure la part des détections correctes : TP / (TP + FP). Le rappel mesure la part des objets annotés retrouvés : TP / (TP + FN). Le F1 combine précision et rappel par une moyenne harmonique, selon le seuil et l’agrégation retenus. Un score de confiance individuel n’est pas la précision du modèle."],
    ["Pourquoi utilisons-nous ONNX Runtime et MLflow ?", "ONNX Runtime exécute l’inférence ONNX sur CPU dans FastAPI. MLflow conserve les paramètres, métriques, artefacts et versions du registre ; les runs importés sont historiques, sans entraînement en direct. Le modèle réellement servi est vérifié séparément par les métadonnées et le SHA-256 de FastAPI ; ouvrir cette FAQ ne lance aucune inférence."],
  ];
  return <section className="view-panel help-page">
    <PageHeader eyebrow="CONSOLE / AIDE / FAQ" title="Aide / FAQ"
      description="Comprendre le projet, les expérimentations et les résultats."
      action={<div className="page-heading-actions">
        <a href="#/analysis" className="button primary">Nouvelle analyse</a>
        {onToggleTheme && <ThemeToggle theme={theme} onToggle={onToggleTheme} />}
      </div>} />
    <article className="surface help-questions" aria-labelledby="help-scientific-title">
      <h2 id="help-scientific-title">Questions scientifiques</h2>
      <div className="faq-list">{scientific.map(([question, answer]) =>
        <Accordion key={question} question={question}>{answer}</Accordion>)}</div>
    </article>
  </section>;
}
