import { Accordion } from "../components/Accordion";
import { PageHeader } from "../components/ui";
import { CLASS_LABELS } from "../presentation";
import { Icon } from "../components/Icon";

export function Help({ metadata }) {
  const questions = [
    [
      "Que signifie ID / OOD ?",
      "ID désigne les domaines sources India et Japan. OOD désigne un domaine géographique différent, ici Czech. Ses résultats sont diagnostiques post hoc et ne valident pas la robustesse en conditions réelles.",
    ],
    [
      "Pourquoi certaines fissures ne sont-elles pas détectées ?",
      "L’échelle du défaut, l’éclairage, le cadrage, le revêtement et le changement de domaine peuvent limiter le modèle. Une photo sans boîte prédite ne prouve pas l’absence de dégradation.",
    ],
    [
      "Comment importer une image ?",
      "Ouvrez Analyse routière, glissez une seule photo dans la zone d’import ou utilisez Sélectionner une image. Lancez ensuite l’analyse lorsque le moteur est prêt.",
    ],
    [
      "Quels formats et quelles limites ?",
      `JPEG et PNG non animés. ${metadata ? `Limites annoncées par l’API : ${(metadata.max_upload_bytes / 1024 / 1024).toLocaleString("fr-FR")} Mio et ${(metadata.max_image_pixels / 1000000).toLocaleString("fr-FR")} millions de pixels.` : "Les limites exactes sont vérifiées à la connexion au backend."}`,
    ],
    [
      "À quoi correspondent les quatre classes ?",
      CLASS_LABELS.map(
        (label, i) =>
          `${["D00", "D10", "D20", "D40"][i]} : ${label.toLowerCase()}`,
      ).join(" ; ") + ".",
    ],
    [
      "Comment interpréter le score et les boîtes ?",
      "Le score est la confiance du modèle, pas une certitude ni une mesure de gravité. La boîte localise le rectangle prédit dans l’image orientée. Ouvrez une détection pour consulter ses coordonnées xyxy.",
    ],
    [
      "Que signifie une absence de détection ?",
      "Aucune boîte n’a dépassé le seuil retourné. Cela ne garantit pas une chaussée sans dégradation : éclairage, échelle, cadrage et domaine peuvent limiter le détecteur.",
    ],
    [
      "Que faire si l’analyse échoue ?",
      "Vérifiez l’état du backend et du modèle, puis le format et la taille du fichier. Un moteur absent ou simulé n’est pas utilisé pour produire des prédictions. Aucune relance d’inférence n’est automatique.",
    ],
    [
      "Pourquoi proposer un PNG serveur ?",
      "Si les dimensions orientées navigateur/serveur diffèrent, les boîtes JSON ne sont pas superposées. Le bouton de secours génère un PNG par une seconde inférence, uniquement à votre demande.",
    ],
    [
      "Les résultats sont-ils un diagnostic de sécurité ?",
      "Non. RoadGuard-OOD est un prototype universitaire. La robustesse hors domaine n’est pas validée et une décision d’inspection humaine reste nécessaire.",
    ],
  ];
  return (
    <section className="view-panel help-page">
      <PageHeader
        eyebrow=""
        title="Documentation et aide"
        description="Importer, comprendre, vérifier : les réponses utiles, au bon endroit."
      />
      <div className="help-layout">
        <aside className="help-intro surface">
          <span className="surface-icon">
            <Icon name="info" size={25} />
          </span>
          <h2>Guide d’utilisation</h2>
          <p>
            La console aide à observer et à documenter. Vous gardez
            l’interprétation du résultat.
          </p>
          <a href="#/analysis" className="button primary">
            Ouvrir l’analyse
          </a>
        </aside>
        <div className="faq-list">
          {questions.map(([question, answer], i) => (
            <Accordion key={question} question={question} defaultOpen={i === 2}>
              {answer}
            </Accordion>
          ))}
        </div>
      </div>
    </section>
  );
}
