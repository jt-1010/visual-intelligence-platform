import type { Lang } from './languages';

/**
 * The fixed wording around the "which one?" buttons. Written out rather than
 * sent to the model: it never changes, has to appear the instant the buttons
 * do, and a small model has been seen to mangle short UI fragments.
 */
export type ChoiceText = {
  whichOne: (quantity: number) => string;
  signOrTap: string;
  /** Wraps the sign name NO, which stays in English: it is the sign's gloss. */
  noneHintBefore: string;
  noneHintAfter: string;
  didYouSign: (hint: string) => [string, string];
  didYouSignOneOf: string;
  noneOfThese: string;
  signNo: string;
  more: (n: number) => string;
};

const EN: ChoiceText = {
  whichOne: (q) => (q > 1 ? `Which one? You asked for ${q}.` : 'Which one?'),
  signOrTap: 'Sign the number or tap it.',
  noneHintBefore: 'Sign',
  noneHintAfter: 'for none of these.',
  didYouSign: () => ['Did you sign', '? Sign it once more, or tap it.'],
  didYouSignOneOf: 'Did you sign one of these?',
  noneOfThese: 'None of these',
  signNo: '(sign NO)',
  more: (n) => `${n} more on the menu. Open Menu to see them all.`,
};

const TEXT: Record<Lang, ChoiceText> = {
  es: {
    whichOne: (q) => (q > 1 ? `¿Cuál? Pediste ${q}.` : '¿Cuál?'),
    signOrTap: 'Haz la seña del número o tócalo.',
    noneHintBefore: 'Haz la seña',
    noneHintAfter: 'si no es ninguno.',
    didYouSign: () => ['¿Hiciste la seña', '? Hazla otra vez o tócala.'],
    didYouSignOneOf: '¿Hiciste una de estas señas?',
    noneOfThese: 'Ninguno',
    signNo: '(seña NO)',
    more: (n) => `${n} más en el menú. Abre el Menú para verlos todos.`,
  },
  zh: {
    whichOne: (q) => (q > 1 ? `哪一个？您要了 ${q} 份。` : '哪一个？'),
    signOrTap: '请打出数字手语或点按选项。',
    noneHintBefore: '都不是请打',
    noneHintAfter: '。',
    didYouSign: () => ['您打的是', '吗？请再打一次，或点按选项。'],
    didYouSignOneOf: '您打的是下面哪一个手语？',
    noneOfThese: '都不是',
    signNo: '（打 NO）',
    more: (n) => `菜单上还有 ${n} 项。打开菜单查看全部。`,
  },
};

export function choiceText(lang: Lang | null): ChoiceText {
  return lang ? TEXT[lang] : EN;
}

/** The fixed wording of the order panel and the receipt shown after confirming. */
export type CartText = {
  yourOrder: string;
  startOver: string;
  empty: string;
  subtotal: string;
  tax: string;
  total: string;
  addFirst: string;
  confirm: string;
  thanks: string;
  orderNumber: (n: number) => string;
  preparing: string;
  noPayment: string;
  receipt: string;
  includesTax: string;
  sentToKitchen: string;
  sendingToKitchen: string;
  newOrder: string;
};

const CART_EN: CartText = {
  yourOrder: 'Your order',
  startOver: 'Start over',
  empty: 'Nothing yet. Tell us what you’d like and it will appear here.',
  subtotal: 'Subtotal',
  tax: 'Tax',
  total: 'Total',
  addFirst: 'Add something first',
  confirm: 'Confirm order',
  thanks: 'Thanks for ordering!',
  orderNumber: (n) => `Order #${n}`,
  preparing: 'Your food is being prepared right now.',
  noPayment: 'No payment needed for demo',
  receipt: 'Your receipt',
  includesTax: 'Includes tax',
  sentToKitchen: 'Sent to kitchen display',
  sendingToKitchen: 'Sending to kitchen…',
  newOrder: 'Start a new order',
};

const CART_TEXT: Record<Lang, CartText> = {
  es: {
    yourOrder: 'Tu pedido',
    startOver: 'Empezar de nuevo',
    empty: 'Todavía nada. Dinos qué quieres y aparecerá aquí.',
    subtotal: 'Subtotal',
    tax: 'Impuestos',
    total: 'Total',
    addFirst: 'Agrega algo primero',
    confirm: 'Confirmar pedido',
    thanks: '¡Gracias por tu pedido!',
    orderNumber: (n) => `Pedido n.º ${n}`,
    preparing: 'Ya estamos preparando tu comida.',
    noPayment: 'No se requiere pago en la demo',
    receipt: 'Tu recibo',
    includesTax: 'Impuestos incluidos',
    sentToKitchen: 'Enviado a la pantalla de cocina',
    sendingToKitchen: 'Enviando a cocina…',
    newOrder: 'Hacer un nuevo pedido',
  },
  zh: {
    yourOrder: '您的订单',
    startOver: '重新开始',
    empty: '还没有商品。告诉我们您想要什么，它会显示在这里。',
    subtotal: '小计',
    tax: '税',
    total: '总计',
    addFirst: '请先添加商品',
    confirm: '确认订单',
    thanks: '感谢您的订购！',
    orderNumber: (n) => `订单 #${n}`,
    preparing: '您的餐点正在准备中。',
    noPayment: '演示无需付款',
    receipt: '您的收据',
    includesTax: '已含税',
    sentToKitchen: '已发送到厨房显示屏',
    sendingToKitchen: '正在发送到厨房…',
    newOrder: '开始新订单',
  },
};

export function cartText(lang: Lang | null): CartText {
  return lang ? CART_TEXT[lang] : CART_EN;
}

/** Everything else written on the ordering page, outside the choices and the order. */
export type PageText = {
  orderHere: string;
  themeLabel: (theme: 'light' | 'dark') => string;
  themeSwitch: (theme: 'light' | 'dark') => string;
  presence: { absent: string; arriving: string; present: string; leaving: string };
  loadingModels: string;
  requestingCamera: string;
  cameraBlocked: string;
  cameraFailed: (detail: string) => string;
  handsVisible: string;
  raiseHands: string;
  conversation: string;
  stepUp: string;
  waysToOrder: string;
  turnLabel: { sign: string; speech: string; text: string; touch: string; other: string };
  youreSigning: string;
  signsSoFar: string;
  keepGoing: string;
  oneMoment: string;
  translating: string;
  couldNotTranslate: string;
  sayItIn: string;
  typeYourOrder: string;
  typePlaceholder: string;
  listening: string;
  micOff: string;
  send: string;
  openMenu: string;
  mute: string;
  unmute: string;
  translateInto: string;
  kitchen: string;
  sentToKitchen: string;
  readAgain: string;
  close: string;
  menu: string;
  fullScreen: string;
  exitFullScreen: string;
  categories: Record<string, string>;
  calories: (n: number) => string;
};

const PAGE_EN: PageText = {
  orderHere: 'Order here',
  themeLabel: (t) => (t === 'light' ? 'Light' : 'Dark'),
  themeSwitch: (t) => `${t === 'light' ? 'Light' : 'Dark'} mode. Switch to ${t === 'light' ? 'dark' : 'light'} mode`,
  presence: {
    absent: 'Step closer to begin',
    arriving: 'Almost there…',
    present: 'I can see you',
    leaving: 'Still there?',
  },
  loadingModels: 'Loading recognition models',
  requestingCamera: 'Requesting camera',
  cameraBlocked: 'Camera access was blocked. Sign language input needs the camera.',
  cameraFailed: (d) => `Could not start the camera: ${d}`,
  handsVisible: 'I can see your hands',
  raiseHands: 'Raise your hands to sign',
  conversation: 'Conversation',
  stepUp: 'Step up to order.',
  waysToOrder: 'Sign, speak, type, or tap the menu — whichever suits you.',
  turnLabel: { sign: 'You signed', speech: 'You said', text: 'You typed', touch: 'You tapped', other: 'You' },
  youreSigning: 'You’re signing',
  signsSoFar: 'Signs recognised so far:',
  keepGoing: 'keep going…',
  oneMoment: 'One moment…',
  translating: 'Translating…',
  couldNotTranslate: 'Could not translate.',
  sayItIn: 'Say it aloud',
  typeYourOrder: 'Type your order',
  typePlaceholder: 'Type what you’d like…',
  listening: 'Listening',
  micOff: 'Mic off',
  send: 'Send',
  openMenu: 'Open menu',
  mute: 'Mute',
  unmute: 'Unmute',
  translateInto: 'Translate signing into',
  kitchen: 'Kitchen',
  sentToKitchen: 'Sent to kitchen',
  readAgain: 'Read again',
  close: 'Close',
  menu: 'Menu',
  fullScreen: 'Full screen',
  exitFullScreen: 'Exit full screen',
  categories: {
    burgers: 'Burgers',
    chicken: 'Chicken',
    sides: 'Sides',
    drinks: 'Drinks',
    desserts: 'Desserts',
    salads: 'Salads',
    breakfast: 'Breakfast',
    combos: 'Meals',
    other: 'More',
  },
  calories: (n) => `${n} cal`,
};

const PAGE_TEXT: Record<Lang, PageText> = {
  es: {
    orderHere: 'Pide aquí',
    themeLabel: (t) => (t === 'light' ? 'Claro' : 'Oscuro'),
    themeSwitch: (t) => `Modo ${t === 'light' ? 'claro' : 'oscuro'}. Cambiar a modo ${t === 'light' ? 'oscuro' : 'claro'}`,
    presence: {
      absent: 'Acércate para empezar',
      arriving: 'Ya casi…',
      present: 'Te veo',
      leaving: '¿Sigues ahí?',
    },
    loadingModels: 'Cargando los modelos de reconocimiento',
    requestingCamera: 'Solicitando la cámara',
    cameraBlocked: 'Se bloqueó el acceso a la cámara. Para usar lengua de señas se necesita la cámara.',
    cameraFailed: (d) => `No se pudo iniciar la cámara: ${d}`,
    handsVisible: 'Veo tus manos',
    raiseHands: 'Levanta las manos para hacer señas',
    conversation: 'Conversación',
    stepUp: 'Acércate para pedir.',
    waysToOrder: 'Haz señas, habla, escribe o toca el menú, como prefieras.',
    turnLabel: { sign: 'Hiciste la seña', speech: 'Dijiste', text: 'Escribiste', touch: 'Tocaste', other: 'Tú' },
    youreSigning: 'Estás haciendo señas',
    signsSoFar: 'Señas reconocidas hasta ahora:',
    keepGoing: 'sigue…',
    oneMoment: 'Un momento…',
    translating: 'Traduciendo…',
    couldNotTranslate: 'No se pudo traducir.',
    sayItIn: 'Decirlo en voz alta',
    typeYourOrder: 'Escribe tu pedido',
    typePlaceholder: 'Escribe lo que quieres…',
    listening: 'Escuchando',
    micOff: 'Micrófono apagado',
    send: 'Enviar',
    openMenu: 'Abrir menú',
    mute: 'Silenciar',
    unmute: 'Activar sonido',
    translateInto: 'Traducir las señas a',
    kitchen: 'Cocina',
    sentToKitchen: 'Enviado a cocina',
    readAgain: 'Leer de nuevo',
    close: 'Cerrar',
    menu: 'Menú',
    fullScreen: 'Pantalla completa',
    exitFullScreen: 'Salir de pantalla completa',
    categories: {
      burgers: 'Hamburguesas',
      chicken: 'Pollo',
      sides: 'Acompañamientos',
      drinks: 'Bebidas',
      desserts: 'Postres',
      salads: 'Ensaladas',
      breakfast: 'Desayuno',
      combos: 'Combos',
      other: 'Más',
    },
    calories: (n) => `${n} cal`,
  },
  zh: {
    orderHere: '在此点餐',
    themeLabel: (t) => (t === 'light' ? '浅色' : '深色'),
    themeSwitch: (t) => `${t === 'light' ? '浅色' : '深色'}模式。切换到${t === 'light' ? '深色' : '浅色'}模式`,
    presence: {
      absent: '请走近一点开始',
      arriving: '快好了…',
      present: '我能看到您',
      leaving: '您还在吗？',
    },
    loadingModels: '正在加载识别模型',
    requestingCamera: '正在请求摄像头',
    cameraBlocked: '摄像头访问被阻止。手语输入需要使用摄像头。',
    cameraFailed: (d) => `无法启动摄像头：${d}`,
    handsVisible: '我能看到您的手',
    raiseHands: '请举起双手打手语',
    conversation: '对话',
    stepUp: '请上前点餐。',
    waysToOrder: '打手语、说话、打字或点按菜单，怎么方便怎么来。',
    turnLabel: { sign: '您打的手语', speech: '您说的', text: '您输入的', touch: '您点按的', other: '您' },
    youreSigning: '您正在打手语',
    signsSoFar: '目前识别到的手语：',
    keepGoing: '请继续…',
    oneMoment: '请稍候…',
    translating: '正在翻译…',
    couldNotTranslate: '无法翻译。',
    sayItIn: '朗读出来',
    typeYourOrder: '输入您的订单',
    typePlaceholder: '输入您想要的…',
    listening: '正在聆听',
    micOff: '麦克风已关',
    send: '发送',
    openMenu: '打开菜单',
    mute: '静音',
    unmute: '取消静音',
    translateInto: '将手语翻译成',
    kitchen: '厨房',
    sentToKitchen: '已发送到厨房',
    readAgain: '再读一遍',
    close: '关闭',
    menu: '菜单',
    fullScreen: '全屏',
    exitFullScreen: '退出全屏',
    categories: {
      burgers: '汉堡',
      chicken: '鸡肉',
      sides: '小食',
      drinks: '饮料',
      desserts: '甜点',
      salads: '沙拉',
      breakfast: '早餐',
      combos: '套餐',
      other: '更多',
    },
    calories: (n) => `${n} 卡`,
  },
};

export function pageText(lang: Lang | null): PageText {
  return lang ? PAGE_TEXT[lang] : PAGE_EN;
}
